import torch

class MLP(torch.nn.Module):
    def __init__(self, in_dim, hidden_dims, dropout=0.1, final_activation=None):
        super(MLP, self).__init__()

        self.lin = torch.nn.Sequential()
        layer_sizes = [in_dim] + hidden_dims[:-1]

        if len(layer_sizes) > 1:
            for curr_size, next_size in zip(layer_sizes[:-1], layer_sizes[1:]):
                self.lin.append(torch.nn.Linear(curr_size, next_size))
                self.lin.append(torch.nn.ReLU())
                self.lin.append(torch.nn.Dropout(dropout))

        self.lin.append(torch.nn.Linear(layer_sizes[-1], hidden_dims[-1]))
        if final_activation == 'relu':
            self.lin.append(torch.nn.ReLU())
        elif final_activation == 'sigmoid':
            self.lin.append(torch.nn.Sigmoid())
        elif final_activation == 'softmax':
            self.lin.append(torch.nn.Softmax())
            
    def forward(self, x):
        return self.lin(x)
