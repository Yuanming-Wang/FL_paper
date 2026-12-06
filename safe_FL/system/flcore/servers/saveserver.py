# PFLlib: Personalized Federated Learning Algorithm Library
# Copyright (C) 2021  Jianqing Zhang

# This program is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation; either version 2 of the License, or
# (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.

# You should have received a copy of the GNU General Public License along
# with this program; if not, write to the Free Software Foundation, Inc.,
# 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.

import copy
import random
import time

import matplotlib.pyplot as plt
import torch
import torchvision
from flcore.clients.save_client import exp_client
from flcore.servers.serverbase import Server
from flcore.servers.reconstructor import GradientReconstructor, privacy_score
from flcore.servers.inversefed import consts
import torch.nn as nn
from flcore.servers.inversefed.pytorch_ssim_master import pytorch_ssim
import numpy as np
from threading import Thread
import torchvision.transforms as transforms
from sklearn.preprocessing import label_binarize
from utils.data_utils import read_client_data
from torch.utils.data import DataLoader

ratio = 0.1
min_decision = 6

class exp(Server):
    def restore_training_state(self, checkpoint_path, curves_path):
        from flcore.servers.server_privacy import AdapLDPFL
        AdapLDPFL.restore_training_state(self,checkpoint_path,curves_path)

    def __init__(self, args, times):
        super().__init__(args, times)

        self.Budget = []
        self.server_learning_rate = args.server_learning_rate
        sizes = [p.numel() for p in self.global_model.parameters()]
        self.total_layer = len(sizes)
        self.suffix_fractions = np.cumsum([0, *reversed(sizes)]) / sum(sizes)
        self.min_decision = min(min_decision, self.total_layer)
        self.communication_coefficient = float(getattr(args, 'adapcta_comm_coefficient', 0.09))
        if not np.isfinite(self.communication_coefficient) or self.communication_coefficient < 0:
            raise ValueError('Adap-CTA requires a finite, nonnegative communication coefficient')
        self.fixed_decision_l = getattr(args, "fixed_decision_l", None)
        if self.fixed_decision_l is not None:
            lower = 1 if getattr(args, 'allow_short_decision', False) else self.min_decision
            if not lower <= self.fixed_decision_l <= self.total_layer:
                raise ValueError(f'fixed suffix must be between {lower} and {self.total_layer} blocks')
        zero_control = getattr(args, 'adapcta_zero_server_control', False)
        self.adapcta_metadata = dict(
            sc_initialization='zero' if zero_control else 'mean_initial_client_controls',
            control_protocol='original_v1' if zero_control else 'consistent_v2',
            decision_protocol='fixed_suffix' if self.fixed_decision_l is not None else 'eq18_synchronous',
            communication_coefficient=self.communication_coefficient,
            fixed_decision_l=self.fixed_decision_l,
            control_warmup_rounds=getattr(args, 'adapcta_control_warmup', 0),
            balance_control=getattr(args, 'adapcta_balance_control', False),
        )
        self.set_slow_clients()
        self.set_clients(exp_client)
        for client in self.clients:
            client.decision_l = self.fixed_decision_l or self.min_decision
        print(f"\nJoin ratio / total clients: {self.join_ratio} / {self.num_clients}")
        print("Adap-CTA settings:", self.adapcta_metadata, flush=True)
        self.round_index = 5
        self.total_cost = []
        self.slope = 0
        self.total_train_cost = []
        self.round_privacy_cost = []
        self.round_energy_cost = []
        self.round_model_cost = []
        self.round_total_cost = []
        self.convergence_round = None
        self.p_count = 0
        self.rs_test_acc=[]

        self.old_model = self.global_model

    def train(self):
        for i in range(getattr(self,'start_round',0),self.global_rounds):
            self.current_round = i
            s_t = time.time()
            self.selected_clients = self.select_clients()

            self.send_models()

            for c in self.selected_clients:
                c.model.to(c.device)

            self.make_clients_decision()

            for client in self.selected_clients:
                client._adaptive_round = i
                client.train()

            self.receive_models()
            self.aggregate_parameters()
            self.evaluate()

            for c in self.selected_clients:
                c.model.to('cpu')
            self.Budget.append(time.time() - s_t)

            if self.auto_break and self.check_done(acc_lss=[self.rs_test_acc], top_cnt=self.top_cnt):
                break

        print("\nBest accuracy.")
        print(max(self.rs_test_acc))
        print("\nAverage time cost per round.")
        measured_rounds = self.Budget[1:] or self.Budget
        print(sum(measured_rounds) / len(measured_rounds))

        self.save_results()
        self.save_global_model()

        if self.num_new_clients > 0:
            self.eval_new_clients = True
            self.set_new_clients(clientSCAFFOLD)
            print(f"\n-------------Fine tuning round-------------")
            print("\nEvaluate new clients")
            self.evaluate()

    def send_models(self, train_flag=False):
        assert (len(self.clients) > 0)

        # Only selected clients train this round. Keeping the other 90 client
        # copies on the accelerator wastes memory and can OOM Adap-CTA on 16G.
        for client in self.selected_clients:
            start_time = time.time()

            client.set_parameters(self.global_model, self.global_c)

            client.send_time_cost['num_rounds'] += 1
            client.send_time_cost['total_cost'] += 2 * (time.time() - start_time)

    def receive_models(self):
        # assert (len(self.selected_clients) > 0)

        # active_clients = random.sample(
        #     self.selected_clients, int((1-self.client_drop_rate) * self.current_num_join_clients))
        active_clients = self.selected_clients
        self.uploaded_ids = []
        self.uploaded_weights = []
        tot_samples = 0
        # self.delta_ys = []
        # self.delta_cs = []
        for client in self.selected_clients:
            try:
                client_time_cost = client.train_time_cost['total_cost'] / client.train_time_cost['num_rounds'] + \
                                   client.send_time_cost['total_cost'] / client.send_time_cost['num_rounds']
            except ZeroDivisionError:
                client_time_cost = 0
            if client_time_cost <= self.time_threthold:
                tot_samples += client.train_samples
                self.uploaded_ids.append(client.id)
                self.uploaded_weights.append(client.train_samples)
                # self.delta_ys.append(client.delta_y)
                # self.delta_cs.append(client.delta_c)
        for i, w in enumerate(self.uploaded_weights):
            self.uploaded_weights[i] = w / tot_samples

    def aggregate_parameters(self):
        # original version
        # for dy, dc in zip(self.delta_ys, self.delta_cs):
        #     for server_param, client_param in zip(self.global_model.parameters(), dy):
        #         server_param.data += client_param.data.clone() / self.num_join_clients * self.server_learning_rate
        #     for server_param, client_param in zip(self.global_c, dc):
        #         server_param.data += client_param.data.clone() / self.num_join_clients * self.server_learning_rate

        # save GPU memory
        global_model = copy.deepcopy(self.global_model)
        global_c = copy.deepcopy(self.global_c)
        for client in self.selected_clients:
            dy, dc = client.delta_yc()
            for server_param, client_param in zip(global_model.parameters(), dy):
                server_param.data += client_param.data.clone() / len(self.selected_clients) * self.server_learning_rate
            for server_param, client_param in zip(global_c, dc):
                server_param.data += client_param.data.clone() / self.num_clients

        self.global_model = global_model
        self.global_c = global_c

    # fine-tuning on new clients
    def fine_tuning_new_clients(self):
        for client in self.new_clients:
            client.set_parameters(self.global_model, self.global_c)
            opt = torch.optim.SGD(client.model.parameters(), lr=self.learning_rate)
            CEloss = torch.nn.CrossEntropyLoss()
            trainloader = client.load_train_data()
            client.model.train()
            for e in range(self.fine_tuning_epoch_new):
                for i, (x, y) in enumerate(trainloader):
                    if type(x) == type([]):
                        x[0] = x[0].to(client.device)
                    else:
                        x = x.to(client.device)
                    y = y.to(client.device)
                    output = client.model(x)
                    loss = CEloss(output, y)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

    def stage_cost(self, coverage, others_sum, participants):
        """Equation (18), omitting the strategy-independent constant."""
        return (np.exp(-coverage) + self.communication_coefficient * (1 + coverage)
                + np.sqrt((others_sum + coverage) / participants))

    def make_clients_decision(self):
        if self.fixed_decision_l is not None:
            for client in self.selected_clients:
                client.decision_l = self.fixed_decision_l
            return

        decisions = np.array([client.decision_l for client in self.selected_clients])
        candidates = self.suffix_fractions[self.min_decision:]
        rows = np.arange(len(decisions))
        seen = set()
        while tuple(decisions) not in seen:
            seen.add(tuple(decisions))
            coverage = self.suffix_fractions[decisions]
            others = coverage.sum() - coverage
            # Every client's comparison uses the same previous sweep (Algorithm 1, line 7).
            costs = self.stage_cost(candidates, others[:, None], len(decisions))
            best = costs.argmin(axis=1)
            improved = costs[rows, best] < costs[rows, decisions - self.min_decision]
            if not improved.any():
                break
            decisions[improved] = best[improved] + self.min_decision
        else:
            raise RuntimeError('Algorithm 1 revisited a suffix profile before reaching equilibrium')
        for client, decision in zip(self.selected_clients, decisions):
            client.decision_l = int(decision)

    def reconstructor_process(self, model, dataset):
        model_name = 'ResNet10'
        global_model = model
        device = self.device
        dm = torch.as_tensor(consts.cifar10_mean, device=device)[:, None, None]
        ds = torch.as_tensor(consts.cifar10_std, device=device)[:, None, None]
        total_score = []
        for count, (x, y) in enumerate(dataset):
            x_index, y_index = x, y
            x, y = x.to(device), y.to(device)
            if count == 4:
                break

            global_model.eval()

            self.imshow(torchvision.utils.make_grid(x_index))
            loss_fn = nn.CrossEntropyLoss().to(device)
            # x.to('device')
            target_loss = loss_fn(global_model(x), y)
            target_gradient = torch.autograd.grad(target_loss, global_model.parameters())
            target_gradient = [grad.detach() for grad in target_gradient]

            reconstructor = GradientReconstructor(model_name, global_model, device, (dm, ds))
            x_hat, stats = reconstructor.reconstruct(target_gradient, y, x.shape[1:])
            x_hat_index = x_hat.cpu()
            # x_hat_index.data.cpu().numpy()

            self.imshow(torchvision.utils.make_grid(x_hat_index))

            score = pytorch_ssim.ssim(x, x_hat).to('cpu')
            total_score.append(score)
        return total_score

    def imshow(self, img):
        img = img / 2 + 0.5  # 反归一化
        npimg = img.numpy()
        plt.imshow(np.transpose(npimg, (1, 2, 0)))  # 转换维度以适应matplotlib
        plt.show()
        plt.savefig("img_{}_.png".format(self.p_count), format='png', dpi=300)
        self.p_count += 1

    def evaluate(self, acc=None, loss=None):
        return super().evaluate(acc, loss)

