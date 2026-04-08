import torch


class NodeMLPPredictor(torch.nn.Module):
    def __init__(self, node_emb_dim, hidden_dims, dropout):
        super(NodeMLPPredictor, self).__init__()

        self.lin = torch.nn.Sequential()
        layer_sizes = [node_emb_dim] + hidden_dims

        for curr_size, next_size in zip(layer_sizes[:-1], layer_sizes[1:]):
            self.lin.append(torch.nn.Linear(curr_size, next_size))
            self.lin.append(torch.nn.ReLU())
            self.lin.append(torch.nn.Dropout(dropout))

        self.lin.append(torch.nn.Linear(layer_sizes[-1], 1))
        self.lin.append(torch.nn.Sigmoid())

    def forward(self, node_reps):
        return self.lin(node_reps)
            

