"""Run with Python: check masked SGD, the paper potential, and streaming aggregation."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'system'))
from flcore.optimizers.fedoptimizer import S_SCAFFOLDOptimizer
from flcore.servers.saveserver import exp
from flcore.servers.server_privacy import AdapLDPFL
from flcore.servers.serverbase import Server
from flcore.servers.serverS_scaffold import S_SCAFFOLD
import flcore.servers.serverbase as serverbase
from flcore.trainmodel.transformer import TransformerModel

parameters = [torch.nn.Parameter(torch.ones(1)) for _ in range(3)]
optimizer = S_SCAFFOLDOptimizer(parameters, lr=0.1, total_layer=3)
for parameter in parameters:
    parameter.grad = torch.full_like(parameter, 2)
optimizer.step([torch.full_like(p, 3) for p in parameters], [torch.ones_like(p) for p in parameters], 1)
assert torch.allclose(torch.cat(parameters), torch.tensor([0.8, 0.8, 0.6]))
assert np.isfinite(optimizer.round_diagnostics).all()

# A selected subset must preserve the mean of all client controls, including
# nonparticipating clients, when the initial controls are nonzero.
control_server=object.__new__(Server)
control_server.args=SimpleNamespace(model=torch.nn.Linear(1,1,bias=False),target_accuracy=.5)
control_server.global_model=control_server.args.model
control_server.num_clients=4
control_server.dataset='control_check'
control_server.algorithm='SCAFFOLD'
control_server.clients=[]
control_server.train_slow_clients=control_server.send_slow_clients=[False]*4
def control_client(args,id,**kwargs):
    model=copy.deepcopy(args.model)
    return SimpleNamespace(id=id,model=model,train_samples=1,test_samples=1,
                           client_c=[torch.full_like(p,float(id+1)) for p in model.parameters()])
read_client_data=serverbase.read_client_data
try:
    serverbase.read_client_data=lambda *a,**k: [0]
    for algorithm, metadata, expected in (
        ('SCAFFOLD', {}, 2.5),
        ('Adap-CTA', {'sc_initialization': 'mean_initial_client_controls'}, 2.5),
        ('Adap-CTA', {'sc_initialization': 'zero'}, 0.),
    ):
        control_server.algorithm = algorithm
        control_server.adapcta_metadata = metadata
        control_server.clients = []
        control_server.set_clients(control_client)
        assert torch.allclose(control_server.global_c[0], torch.tensor([[expected]]))
finally:
    serverbase.read_client_data=read_client_data
for server_type in (exp,S_SCAFFOLD):
    partial=object.__new__(server_type)
    partial.global_model=torch.nn.Linear(1,1,bias=False)
    partial.global_model.weight.data.fill_(1)
    partial.global_c=[torch.tensor([[2.5]])]
    partial.num_clients,partial.num_join_clients,partial.server_learning_rate=4,2,1
    partial.selected_clients=[SimpleNamespace(delta_yc=lambda dy=dy,dc=dc:
        ([torch.tensor([[dy]])],[torch.tensor([[dc]])])) for dy,dc in ((1.,4.),(3.,-2.))]
    partial.aggregate_parameters()
    assert torch.allclose(partial.global_model.weight,torch.tensor([[3.]]))
    assert torch.allclose(partial.global_c[0],torch.tensor([[(5.+2.+3.+2.)/4]]))

game = object.__new__(exp)
from torchvision.models import resnet18
sizes = [p.numel() for p in resnet18(num_classes=10).parameters()]
game.suffix_fractions = np.cumsum([0, *reversed(sizes)]) / sum(sizes)
game.min_decision, game.fixed_decision_l = 6, None
game.selected_clients = [SimpleNamespace(decision_l=6) for _ in range(10)]
np.testing.assert_allclose(game.suffix_fractions[[7, 13, 17]], [.2116, .4345, .7511], atol=.00005)
for coefficient, expected in ((.42, 17), (.09, len(sizes))):
    game.communication_coefficient = coefficient
    game.make_clients_decision()
    assert [c.decision_l for c in game.selected_clients] == [expected] * 10
    coverage = game.suffix_fractions[expected]
    costs = game.stage_cost(game.suffix_fractions[6:], 9 * coverage, 10)
    assert costs[expected - 6] == min(costs)
for fixed in (7, 13):
    game.fixed_decision_l = fixed
    game.make_clients_decision()
    assert all(c.decision_l == fixed for c in game.selected_clients)

server = object.__new__(AdapLDPFL)
server.args = SimpleNamespace(adapldp_direction_rate=.5)
server.global_model = torch.nn.Linear(2, 2, bias=False)
server.global_model.weight.data.fill_(1)
server._last_global_delta = torch.tensor([0., 1., 1., 0.])
server.uploaded_weights = [.25, .75]
server.uploaded_models = [copy.deepcopy(server.global_model) for _ in range(2)]
for model, value in zip(server.uploaded_models, (3, 5)):
    model.weight.data.fill_(value)
server.aggregate_parameters()
assert torch.allclose(server.global_model.weight, torch.tensor([[2.75, 4.5], [4.5, 2.75]]))

model=TransformerModel(80,64,4,2,80,d_hid=128,pooling='last')
output=model((torch.randint(80,(2,80)),torch.tensor([80,65])))
loss=torch.nn.functional.cross_entropy(output,torch.tensor([0,79]))
loss.backward()
assert output.shape==(2,80) and all(torch.isfinite(p.grad).all() for p in model.parameters())

print('PASS: masked correction, consistent control initialization and subset updates, finite diagnostics, stable best responses, equivalent streaming aggregation, text backward')
