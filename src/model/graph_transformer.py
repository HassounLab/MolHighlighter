import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence

from typing import Union

import math

class GraphBatchContainer:
    """ Stores node, edge and graph attributes for a batch of graphs and can mask nodes and change dtype
    """

    def __init__(self, node_reps, edge_reps, graph_rep):
        """ Stores batch of nodes, edge, and graph attributes

        :param node_reps: node representation of each node in each graph in the batch
        :type node_reps: torch.tensor [B_batch_size x N_num_nodes x Dn_node_dim]
        :param edge_reps: edge representation of each edge in each graph in the batch
        :type edge_reps: torch.tensor [B_batch_size x N_num_nodes x N_num_nodes x De_edge_dim]
        :param graph_rep: graph representation of each graph in the batch
        :type graph_rep: torch.tensor [B_batch_size x Dg_graph_dim]
        """
        self.node_reps = node_reps
        self.edge_reps = edge_reps
        self.graph_rep = graph_rep

    def type_as(self, x: torch.Tensor):
        """ Changes device and dtype of stored node, edge, and graph data into the matching device and dtype of the provided tensor parameter

        :param x: tensor with target dtype and device to convert internal data into
        :type x:  torch.tensor

        :return: return instance of self after changing types
        :rtype: GraphBatchContainer
        """

        self.node_reps = self.node_reps.type_as(x)
        self.edge_reps = self.edge_reps.type_as(x)
        self.graph_rep = self.graph_rep.type_as(x)

        return self

    def mask(self, node_mask, collapse=False):
        """ Masks specfied nodes and edges connected to masked nodes

        :param node_mask: binary mask specifies True for nodes which are kept, and False for nodes which should be mask nodes
        :type node_mask: torch.tensor [B_batch_size x N_num_nodes] bool
        :param collapse: When True intended for treaing input as a one-hot replacing each node/edge by an index of the one-hot entry and replacing masking nodes with a -1 index, When False assigns all masked node/edge dimension into 0
        :type collapse: bool, default: False

        :return: return instance of self after masking
        :rtype: GraphBatchContainer
        """
        x_mask = node_mask.unsqueeze(-1)          # bs, n, 1
        e_mask1 = x_mask.unsqueeze(2)             # bs, n, 1, 1
        e_mask2 = x_mask.unsqueeze(1)             # bs, 1, n, 1

        node_mask = node_mask.unsqueeze(-1)       # b, n, 1
        edge_mask = (node_mask.unsqueeze(2)) * (node_mask.unsqueeze(1))  # (b, n, 1, 1) * (b, 1, n, 1) 

        if collapse:
            self.node_reps = torch.argmax(self.node_reps, dim=-1)
            self.edge_reps = torch.argmax(self.edge_reps, dim=-1)

            self.node_reps[node_mask == 0] = - 1
            self.edge_reps[edge_mask.squeeze(-1) == 0] = - 1
        else:
            self.node_reps = self.node_reps * node_mask
            self.edge_reps = self.edge_reps * edge_mask

        return self

class NodePool(nn.Module):
    """Pools node representation into a graph representation. More specifically min, max, mean and std dev. pool are built for each dimension across nodes in the graph and a linear transform is applied on the concatenation of all dimensions and each pool type

    .. math::
        V \in \mathbb{R}^{n \\times d}, \qquad n \\text{ num nodes}, d \\text{ dimension}

    .. math::
        \\text{MLP}( \\text{CONCAT}( \mu(V_{:, 1}), \min(V_{:, 1}), \max(V_{:, 1}), \sigma(V_{:, 1}), \mu(V_{:, 2}), \dots, \sigma(V_{:, n})  ) ) 
    
    """
    def __init__(self, dim_in: int, dim_out: int):
        """ Constructs the linear transform to form final node pool representation

        :param dim_in: dimension of node feature
        :type dim_in: int
        :param dim_out: dimension of representation after pooling, output dimension of linear layer
        :type dim_out: int
        """
        super().__init__()
        self.lin = nn.Linear(4 * dim_in, dim_out)

    def forward(self, node_reps: torch.Tensor) -> torch.Tensor:
        """ Obtains a representation from pooling node features into a graph feature by, using mean, min, max, std pool and running a linear transform on all of the pool to get a final pool rep
        Linear transform uses a fully connected layer concatenating all dimensions for all 4 poolings

        :param node_reps: batch of node features for every node in each graph in the batch
        :type node_reps: torch.tensor [B_batch_size x N_num_nodes x D_in_dim]

        :return: **pool_rep** - representation of each graph after pooling across nodes
        :rtype: torch.tensor [B_batch_size x D_out_dim]
        """

        mean_pool = node_reps.mean(dim=1)
        min_pool = node_reps.min(dim=1)[0]
        max_pool = node_reps.max(dim=1)[0]
        std_pool = node_reps.std(dim=1)

        z = torch.hstack((mean_pool, min_pool, max_pool, std_pool))

        return self.lin(z)

class EdgePool(nn.Module):
    """Pools edge representation into a graph representation. More specifically min, max, mean and std dev. pool are built for each dimension across edges in the graph and a linear transform is applied on the concatenation of all dimensions and each pool type

    Edge version of NodePool, see NodePool for more details
    """

    def __init__(self, dim_in: int, dim_out: int):
        """ Constructs the linear transform to form final node pool representation

        :param dim_in: dimension of edge feature
        :type dim_in: int
        :param dim_out: dimension of representation after pooling, output dimension of linear layer
        :type dim_out: int
        """
        super().__init__()
        self.lin = nn.Linear(4 * dim_in, dim_out)

    def forward(self, edge_reps: torch.Tensor) -> torch.Tensor:
        """ Obtains a representation from pooling edge features into a graph feature by, using mean, min, max, std pool and running a linear transform on all of the pool to get a final pool rep
        Linear transform uses a fully connected layer concatenating all dimensions for all 4 poolings

        :param edge_reps: batch of edge features for every node pair in each graph in the batch
        :type edge_reps: torch.tensor [B_batch_size x N_num_nodes x N_num_nodes x D_in_dim]

        :return: **pool_rep** - representation of each graph after pooling across edges
        :rtype: torch.tensor [B_batch_size x D_out_dim]
        """

        mean_pool = edge_reps.mean(dim=(1,2))
        min_pool = edge_reps.min(dim=2)[0].min(dim=1)[0]
        max_pool = edge_reps.max(dim=2)[0].max(dim=1)[0]
        std_pool = edge_reps.std(dim=(1,2))
        
        z = torch.hstack( (mean_pool, min_pool, max_pool, std_pool) )

        return self.lin(z)



def masked_softmax(x: torch.Tensor, mask: torch.Tensor, **kwargs) -> torch.Tensor:
    """ Applies softmax over only specified entries allowed in mask, other entires will yield a 0 probability

    :param x: tensor to softmax over
    :type x: torch.tensor [\* x D_dim]
    :param mask: binary mask specifies which entries in `x` to use in softmax is mask at index set to True
    :type mask: torch.tensor [\* x D_dim] (same shape as x) bool
    :param kwargs: supports keyword arguments used by torch.softmax
    :type kwargs: dict {str: object}

    :return: **softmax_res** - tensor `x` after applying softmax only on masked entries
    :rtype: torch.tensor [\* x D_dim], same shape as `x`
    """

    if mask.sum() == 0:
        return x

    x_masked = x.clone()
    x_masked[mask == False] = -float("inf")

    return torch.softmax(x_masked, **kwargs)

class FiLM(nn.Module):
    """ Feature-wise Linear Modulation applies a linear transform from some modulation onto network activations, a matrix of interactions between input tokens

    .. math::
        F \in \mathbb{R}^{n \\times d_a} \qquad \\text{be the network activation with }, n \\text{ number of interactions}
    .. math::
        x \in \mathbb{R}^{d_m} \\text{ OR } x \in \mathbb{R}^{n \\times d_m} \qquad \\text{be the modulation input}

    .. math::
        \\text{FiLM}(x, F) = xW_1 + (xW_2) \odot F + F, \qquad W_1, W_2 : \mathbb{R}^{d_m} \longrightarrow \mathbb{R}^{d_a}

    paper link: (`https://ojs.aaai.org/index.php/AAAI/article/view/11671 <https://ojs.aaai.org/index.php/AAAI/article/view/11671>`_)
    
    """

    def __init__(self, modulation_dim: int, activation_dim: int):
        """ Constructor builds linear transforms to apply modulation on network activations

        :param modulation_dim: dimension of modulating input that needs to be projected into activation space
        :type modulation_dim: int
        :param activation_dim: dimension of activation space that modulating input needs to be projected into
        :type activation_dim: int
        """
    
        super().__init__()

        self.proj_modulation = torch.nn.Linear(modulation_dim, activation_dim) # W1
        self.proj_weighting = torch.nn.Linear(modulation_dim, activation_dim) # W2

    def forward(self, modulation_input: torch.Tensor, network_activations: torch.Tensor, modulation_mask: Union[torch.Tensor , None] = None, activation_mask: Union[torch.Tensor, None] = None) -> torch.Tensor:
        """ Applies FiLM transformation to apply `modulation input` onto network activations

        :param modulation_input: input to apply modulation on, calculation is broadcasted when applicable
        :type modulation_input: torch.Tensor [B_batch_size x \* x D1_modulation_dim] float
        :param network_activations: input that will be modulated, includes interaction activations (i.e. attention matrix) between units
        :type network_activations: torch.Tensor [B_batch_size x \* x N_num_interaction x D2_activation_dim] float
        :param modulation_mask: specifies binary mask where True indicates to use corresponding entry in `modulation_input`. By default will use None indicating that all entries are to be used
        :type modulation_mask: torch.tensor [B_batch_size x \* x D1_modulation_dim] bool or None, optional
        :param activation_mask: specifies binary mask where True indicates to use corresponding entry in `network_activations`, entires which are False will return 0. By default will use None indicating that all entries are to be used
        :type activation_mask: torch.tensor [B_batch_size x \* x N_num_interaction x D1_modulation_dim] bool or None, optional

        :return: **modulated_tensor** - result of `network_activations` after modulated by `modulation_input`
        :rtype: torch.Tensor [B_batch_size x \* X N_num_interaction x  D2_activation_dim] float, same shape as `network_activations`
        """

        proj_rep = self.proj_modulation(modulation_input)
        proj_weight = self.proj_weighting(modulation_input)

        if modulation_mask is not None:
            proj_rep = proj_rep * modulation_mask
            proj_weight = proj_weight * modulation_mask

        modulated_tensor = network_activations * (proj_weight + 1) + proj_rep

        if activation_mask is not None:
            modulated_tensor = modulated_tensor * activation_mask

        return modulated_tensor

        

class NodeEdgeBlock(nn.Module):
    """ Self attention layer that also updates the representations on the edges. 
    """

    def __init__(self, node_dim: int, edge_dim: int, graph_dim: int, n_head: int, **kwargs):
        """ Constructor builds attention layers

        :param node_dim: number of dimension in each input node feature
        :type node_dim: int
        :param edge_dim: number of dimension in each input edge feature
        :type edge_dim: int
        :param graph_dim: number of dimension for input graph level feature
        :type graph_dim: int
        :param n_head: number of heads to split node feature into, dx must be divisble by n_head
        :type n_head: int
        :param kwargs: no other keyword arguments are currently supported
        :type kwargs: dict {str: object}
        
        """
        super().__init__()

        assert node_dim % n_head == 0, f"node_dim: {node_dim} -- nhead: {n_head}"
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.graph_dim = graph_dim
        self.head_dim = int(node_dim / n_head)
        self.n_head = n_head

        # Attention
        self.q = torch.nn.Linear(node_dim, node_dim)
        self.k = torch.nn.Linear(node_dim, node_dim)
        self.v = torch.nn.Linear(node_dim, node_dim)

        # FiLM
        self.film_edge_to_node = FiLM(edge_dim, node_dim)
        self.film_graph_to_edge = FiLM(graph_dim, node_dim) # uses output of film_e_to_x, so uses shape of x
        self.film_graph_to_node = FiLM(graph_dim, node_dim)

        # Process y
        self.graph_lin = torch.nn.Linear(graph_dim, graph_dim)
        self.node_pool = NodePool(node_dim, graph_dim)
        self.edge_pool = EdgePool(edge_dim, graph_dim)

        # Output layers
        self.node_out = nn.Linear(node_dim, node_dim)
        self.edge_out = nn.Linear(node_dim, edge_dim)
        self.graph_out = nn.Sequential(nn.Linear(graph_dim, graph_dim), nn.ReLU(), nn.Linear(graph_dim, graph_dim))

    def _forward_graph(self, node_reps: torch.Tensor, edge_reps: torch.Tensor, graph_rep: torch.Tensor) -> torch.Tensor:
        """ Obtains new graph representation from NodeEdgeBlock

        Obtains Node pooling, and Edge pooling, then aggregates node pool, edge pool, and input graph feature followed by a linear transform to form a new graph representation

        .. math::
            \hat{y} = W_3\sigma(W_2(\\text{POOL}(X) + \\text{POOL}(E) + W_1y))

        To handle masking, assume input entries which are masked have a zero value and model procedes as normal (does not drop or skip zero-valued masked entires)

        :param node_reps: input representation for each node in each graph in the batch, masked nodes are filled with zero
        :type node_reps: torch.tensor [B_batch_size x N_num_nodes x Dn_node_dim]
        :param edge_reps: input representation for each edge in each graph in the batch, each edge is stored as an entry of an adjacency matrix, masked edges are filled with zero
        :type edge_reps: torch.tensor [B_batch_size x N_num_nodes x N_num_nodes x De_edge_dim]
        :param graph_rep: input representation for each graph in the batch
        :type graph_rep: torch.tensor [B_batch_size x Dg_graph_dim]

        :return: **new_graph_rep** - new graph representation produced by running NodeEdgeBlock
        :rtype: torch.tensor [B_batch_size x Dg_graph_dim]
        
        """
        
        graph_rep = self.graph_lin(graph_rep)
        pooled_edges = self.edge_pool(edge_reps)
        pooled_nodes = self.node_pool(node_reps)

        new_graph_rep = graph_rep + pooled_nodes + pooled_edges
        new_graph_rep = self.graph_out(new_graph_rep)

        return new_graph_rep

    def _forward_node_attn_edges(self, node_reps: torch.Tensor, edge_reps: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        """ Obtains intermediate edge representations which are later used to from final node and edge represetnations of NodeEdgeBlock

        intermediate edge representations are formed using attention between pairs of nodes cooresponding to edge as well as input edge features

        ..  math::
            Q^h = W^h_1X^h, K^h = W^h_2X^h, \qquad X = \\text{CONCAT}(X^1, X^2, \dots, X^H)

        .. math::
            \\tilde{E}^h_{i,j} = \\text{FiLM}(E, \\frac{Q^h_i \odot K^h_j }{\sqrt{d_h}})

        Applies transformation for each head :math:`h` for :math:`H` total heads by spliting dimension of :math:`X` into :math:`H` equal partitions. In each head the model applies linear transform to get query and key and for each pair of atoms i,j a vector :math:`Q_i` and vector :math:`K_j` employ elementwise multiplication normalized by the head dim :math:`d_h`, this forms an attention matrix. Finally FiLM is applied using input edge features to modulate the attention matrix

        :param node_reps: input representation for each node in each graph in the batch, masked nodes are filled with zero
        :type node_reps: torch.tensor [B_batch_size x N_num_nodes x Dn_node_dim]
        :param edge_reps: input representation for each edge in each graph in the batch, each edge is stored as an entry of an adjacency matrix, masked edges are filled with zero
        :type edge_reps: torch.tensor [B_batch_size x N_num_nodes x N_num_nodes x De_edge_dim]
        :param node_mask: binary mask specifies True for which nodes should be used in the forward
        :type node_mask: torch.tensor [B_batch_size x N_num_nodes] bool

        :return: **edge_z** - representation of edges by all possible atom pairs, masked edges are zero'd out
        :rtype: torch.tensor [B_batch_size x N_num_nodes x N_num_nodes x H_num_heads x Dn_node_dim]
        """

        node_mask = node_mask.unsqueeze(-1)
        edge_mask = node_mask.unsqueeze(2) * node_mask.unsqueeze(1) # (B x n x 1 x 1) * (B x 1 x n x 1)

        # 1. Map node to keys and queries
        Q = self.q(node_reps) * node_mask           
        K = self.k(node_reps) * node_mask           

        # 2. Reshape to (B, n, n_head, d_head) with d_node = n_head * d_head

        Q = Q.reshape((Q.size(0), Q.size(1), self.n_head, self.head_dim))
        K = K.reshape((K.size(0), K.size(1), self.n_head, self.head_dim))

        Q = Q.unsqueeze(2)                              # (bs, 1, n, n_head, d_head)
        K = K.unsqueeze(1)                              # (bs, n, 1, n head, d_head)

        # Compute unnormalized attentions (bs, n, n, n_head, d_head)
        attn = Q * K
        attn = attn / math.sqrt(attn.size(-1))

        edge_z = self.film_edge_to_node(edge_reps, attn.flatten(3,4), modulation_mask=edge_mask ) # FiLM applies elementwise operation, so we can just flatten all heads, and then reshape back to heads at the end
        edge_z = edge_z.reshape((edge_z.size(0), edge_z.size(1), edge_z.size(2), self.n_head, self.head_dim))

        return edge_z

    def _forward_edges(self, edge_z: torch.Tensor, graph_rep: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        """ Obtains new edge representations after applying NodeEdgeBlock

        ..  math::
            \hat{E} = W_1\\text{FiLM}(y, \\tilde{E}), \qquad \\tilde{E} = \\text{CONCAT}(\\tilde{E}^1, \\tilde{E}^2, \dots, \\tilde{E}^H)

        :param edge_z: intermediate representation of edges produced by `_forward_node_attn_edges`, edge representation which includes node attn interactions
        :type edge_z: torch.tensor [B_batch_size x N_num_nodes x N_num_nodes x H_num_heads x Dn_node_dim]
        :param graph_rep: input representation for each graph in the batch
        :type graph_rep: torch.tensor [B_batch_size x Dg_graph_dim]
        :param node_mask: binary mask specifies True for which nodes should be used in the forward
        :type node_mask: torch.tensor [B_batch_size x N_num_nodes] bool
        
        :return: **new_edge_reps** - new edge representation produced by running NodeEdgeBlock
        :rtype: torch.tensor [B_batch_size x N_num_nodes x N_num_nodes x De_edge_dim]
        """

        node_mask = node_mask.unsqueeze(-1)
        edge_mask = node_mask.unsqueeze(2) * node_mask.unsqueeze(1) # (B x n x 1 x 1) * (B x 1 x n x 1)

        # Incorporate y to E
        edge_z = edge_z.flatten(start_dim=3)                      
        new_edge_reps = self.film_graph_to_edge(graph_rep.unsqueeze(1).unsqueeze(1), edge_z)

        # Output E
        new_edge_reps = self.edge_out(new_edge_reps) * edge_mask      

        return new_edge_reps

    def _forward_nodes(self, node_reps: torch.Tensor, edge_z: torch.Tensor, graph_rep: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        """ Obtains new node represntations after applying NodeEdgeBlock

        ..  math::
            V^h = W^h_1X^h, \qquad X = \\text{CONCAT}(X^1, X^2, \dots, X^H)

        ..  math::
            v^h \in V^h, \qquad \\tilde{e}^h \in \\tilde{E}^h

        :math:`v^h \in \mathbb{R}^n` stores at each node of n nodes, the value of that node at a specific dimension, similarly :math:`\\tilde{e}^h \in \mathbb{R}^{n \\times n }` stores at each edge (i,j) the value at a specific dimension

        ..  math::
            \\tilde{x^h} = \\text{SOFTMAX}(\\tilde{e}^h) v^h

        ..  math::
            \\tilde{X} = \\text{CONCAT}(\\tilde{X}^1, \\tilde{X}^2, \dots, \\tilde{X}^H)

        :math:`\\tilde{X} \in \mathbb{R}^{n \\times d*H}` combines all heads and all dimension with, n nodes, H heads, and d dimenions

        ..  math::
            \hat{X} = W_1\\text{FiLM}(y, \\tilde{X})

        NodeEdgeBlock uses intermediate edge representation as attention matrix and nodes to transform into values. Attention is attend on a per-head and per-dimension basis and then concantenated back togethor. Finally FiLM is applied modulating attented values with graph features and a last linear layer is applied
        
        :param node_reps: input representation for each node in each graph in the batch, masked nodes are filled with zero
        :type node_reps: torch.tensor [B_batch_size x N_num_nodes x Dn_node_dim]
        :param edge_z: intermediate representation of edges produced by `_forward_node_attn_edges`, edge representation which includes node attn interactions
        :type edge_z: torch.tensor [B_batch_size x N_num_nodes x N_num_nodes x H_num_heads x Dn_node_dim]
        :param graph_rep: input representation for each graph in the batch
        :type graph_rep: torch.tensor [B_batch_size x Dg_graph_dim]
        :param node_mask: binary mask specifies True for which nodes should be used in the forward
        :type node_mask: torch.tensor [B_batch_size x N_num_nodes] bool

        :return: **new_node_reps** - new representation of nodes after applying NodeEdgeBlock
        :rtype: torch.tensor [B_batch_size x N_num_nodes x Dn_node_dim]
        """
        _, n, _ = node_reps.shape

        node_mask = node_mask.unsqueeze(-1)
        softmax_mask = node_mask.unsqueeze(1).expand(-1, n, -1, self.n_head) # (B x n x n x H)  # extend node mask down all rows of adj matrix

        # Compute attentions
        attn = masked_softmax(edge_z, softmax_mask, dim=2)  

        V = self.v(node_reps) * node_mask                     
        V = V.reshape((V.size(0), V.size(1), self.n_head, self.head_dim))
        V = V.unsqueeze(1)                                     

        # Compute weighted values
        weighted_V = attn * V
        weighted_V = weighted_V.sum(dim=2)

        # Send output to input dim
        weighted_V = weighted_V.flatten(start_dim=2)            
        
        # Incorporate y to X
        new_node_reps = self.film_graph_to_node(graph_rep.unsqueeze(1), weighted_V)

        # Output X
        new_node_reps = self.node_out(new_node_reps) * node_mask

        return new_node_reps

    

    def forward(self, node_reps: torch.Tensor, edge_reps: torch.Tensor, graph_rep: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        """ Run NodeEdgeBlock

        ..  math::
            X \\text{ - node representations }, E \\text{ - edge representations }, y \\text{ - and graph rerpresentation }

        see other private function for more details

        :param node_reps: input representation for each node in each graph in the batch, masked nodes are filled with zero
        :type node_reps: torch.tensor [B_batch_size x N_num_nodes x Dn_node_dim]
        :param graph_rep: input representation for each graph in the batch
        :type graph_rep: torch.tensor [B_batch_size x Dg_graph_dim]
        :param node_mask: binary mask specifies True for which nodes should be used in the forward
        :type node_mask: torch.tensor [B_batch_size x N_num_nodes] bool

        :returns: new_reps after running NodeEdgeBlock
        :rtype: tuple of 3 tensors
        :return: **new_node_reps** - new representation of nodes after applying NodeEdgeBlock
        :rtype: torch.tensor [B_batch_size x N_num_nodes x Dn_node_dim]
        :return: **new_edge_reps** - new edge representation produced by running NodeEdgeBlock
        :rtype: torch.tensor [B_batch_size x N_num_nodes x N_num_nodes x De_edge_dim]
        :return: **new_graph_rep** - new graph representation produced by running NodeEdgeBlock
        :rtype: torch.tensor [B_batch_size x Dg_graph_dim]
        """


        # Calculate intermediate edge representation
        edge_z = self._forward_node_attn_edges(node_reps, edge_reps, node_mask)

        new_edge_reps = self._forward_edges(edge_z, graph_rep, node_mask)
        
        new_node_reps = self._forward_nodes(node_reps, edge_z, graph_rep, node_mask)

        new_graph_rep = self._forward_graph(node_reps, edge_reps, graph_rep)

        return new_node_reps, new_edge_reps, new_graph_rep

class XEyTransformerLayer(nn.Module):
    """ Transformer that updates node, edge and global features

        Applies NodeEdgeBlock layer and 2 MLP layers with dropout, norm ending with a residual connection and norm forming an XEyTransformerLayer
    """
    def __init__(self, node_dim: int, edge_dim: int, graph_dim: int, n_head: int, node_ff_dim: int = 2048,
                 edge_ff_dim: int = 128, graph_ff_dim: int = 2048, dropout: float = 0.1,
                 layer_norm_eps: float = 1e-5, device=None, dtype=None) -> None:

        """ Constructs NodeEdgeBlock and 2 additional layers of trasformation

        :param node_dim: number of dims of each node feature
        :type node_dim: int
        :param edge_dim: number of dims of each edge feature
        :type edge_dim: int
        :param graph_dim: number of dims of graph feature
        :type graph_dim: int
        :param n_head: number of heads used in NodeEdgeBlock
        :type n_head: int
        :param node_ff_dim: latent embedding dimension to feedforward transform node feature into
        :type node_ff_dim: int
        :param edge_ff_dim: latent embedding dimension to feedforward transform edge feature into
        :type edge_ff_dim: int
        :param graph_ff_dim: latent embedding dimension to feedforward transform graph feature into
        :type graph_ff_dim: int
        :param dropout: dropout rate, proportion of nodes to randomly dropout
        :type dropout: float
        :param layer_norm_eps: epsilon of layer_norm, small epsilon add to varaince calculation to avoid divide by zero
        :type layer_norm_eps: float
        :param device: device to put the model on, when default None, will use cpu
        :type device: torch.Device or None, default: None
        :param dtype: specifies dtype of model weights and other calculations, wehn default None, will let torch to automatically decide
        :type dtype: torch.dtype or None, default: None
        """


        kw = {'device': device, 'dtype': dtype}
        super().__init__()

        self.self_attn = NodeEdgeBlock(node_dim, edge_dim, graph_dim, n_head, **kw)

        self.lin_node1 = torch.nn.Linear(node_dim, node_ff_dim, **kw)
        self.lin_node2 = torch.nn.Linear(node_ff_dim, node_dim, **kw)
        self.norm_node1 = torch.nn.LayerNorm(node_dim, eps=layer_norm_eps, **kw)
        self.norm_node2 = torch.nn.LayerNorm(node_dim, eps=layer_norm_eps, **kw)
        self.dropout_node1 = torch.nn.Dropout(dropout)
        self.dropout_node2 = torch.nn.Dropout(dropout)
        self.dropout_node3 = torch.nn.Dropout(dropout)

        self.lin_edge1 = torch.nn.Linear(edge_dim, edge_ff_dim, **kw)
        self.lin_edge2 = torch.nn.Linear(edge_ff_dim, edge_dim, **kw)
        self.norm_edge1 = torch.nn.LayerNorm(edge_dim, eps=layer_norm_eps, **kw)
        self.norm_edge2 = torch.nn.LayerNorm(edge_dim, eps=layer_norm_eps, **kw)
        self.dropout_edge1 = torch.nn.Dropout(dropout)
        self.dropout_edge2 = torch.nn.Dropout(dropout)
        self.dropout_edge3 = torch.nn.Dropout(dropout)

        self.lin_graph1 = torch.nn.Linear(graph_dim, graph_ff_dim, **kw)
        self.lin_graph2 = torch.nn.Linear(graph_ff_dim, graph_dim, **kw)
        self.norm_graph1 = torch.nn.LayerNorm(graph_dim, eps=layer_norm_eps, **kw)
        self.norm_graph2 = torch.nn.LayerNorm(graph_dim, eps=layer_norm_eps, **kw)
        self.dropout_graph1 = torch.nn.Dropout(dropout)
        self.dropout_graph2 = torch.nn.Dropout(dropout)
        self.dropout_graph3 = torch.nn.Dropout(dropout)

        self.activation = torch.nn.functional.relu

    def forward(self, node_reps: torch.Tensor, edge_reps: torch.Tensor, graph_rep: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        """ Pass the input through the encoder layer.

        Employs linear, relu, layer norm, dropout and residual connections, same operation is applied on nodes, edges and graph representations

        ..  math::
            L_1(X) = \\text{DROPOUT}(\sigma(W_1 X)), \qquad W_1 : \mathbb{R}^{d} \longrightarrow \mathbb{R}^{d_{ff}}

        ..  math::
            L_2(X) = \\text{DROPOUT}(W_2 X), \qquad W_2 : \mathbb{R}^{d_{ff}} \longrightarrow \mathbb{R}^{d}

        ..  math::
            Z = \\text{NORM}(X + \\text{DROPOUT}(\\text{NODE-EDGE-BLOCK}(X)))

        ..  math::
            \hat{y} = \\text{NORM}(Z + L_2(L_1(Z)))

        :param node_reps: representation of each input node for each graph in the batch
        :type node_reps: torch.tensor [B_batch_size x N_num_nodes x Dn_node_dim]
        :param edge_reps: representation of each input edge for each graph in the batch
        :type edge_reps: torch.tensor [B_batch_size x N_num_nodes x N_num_nodes x De_edge_dim]
        :param graph_rep: input graph representations in each graph in the batch
        :type graph_rep: torch.tensor [B_batch_size x Dg_graph_dim]
        :param node_mask: binary mask, where entries are True, those nodes will be used for transformation
        :type node_mask: torch.tensor [B_batch_size x N_num_nodes] bool

        :returns: new_reps after running XEyTransformerLayer
        :rtype: tuple of 3 tensors
        :return: **new_node_reps** - new representation of nodes after applying XEyTransformerLayer, same shape as `node_reps`
        :rtype: torch.tensor [B_batch_size x N_num_nodes x Dn_node_dim]
        :return: **new_edge_reps** - new edge representation produced by running XEyTransformerLayer, same shape as `edge_reps`
        :rtype: torch.tensor [B_batch_size x N_num_nodes x N_num_nodes x De_edge_dim]
        :return: **new_graph_rep** - new graph representation produced by running XEyTransformerLayer, same shape as `graph_rep`
        :rtype: torch.tensor [B_batch_size x Dg_graph_dim]
        """

        new_node_reps, new_edge_reps, new_graph_rep = self.self_attn(node_reps, edge_reps, graph_rep, node_mask=node_mask)

        # node rep forward
        node_z = self.norm_node1(node_reps + self.dropout_node1(new_node_reps))
        node_l1 = self.dropout_node2(self.activation(self.lin_node1(node_z)))
        node_l2 = self.dropout_node3(self.lin_node2(node_l1))

        new_node_reps = self.norm_node2( node_z + node_l2)

        # edge rep forward
        edge_z = self.norm_edge1(edge_reps + self.dropout_edge1(new_edge_reps))
        edge_l1 = self.dropout_edge2(self.activation(self.lin_edge1(edge_z)))
        edge_l2 = self.dropout_edge3(self.lin_edge2(edge_l1))

        new_edge_reps = self.norm_edge2(edge_z + edge_l2)

        # graph rep forward
        graph_z = self.norm_graph1(graph_rep + self.dropout_graph1(new_graph_rep))
        graph_l1 = self.dropout_graph2(self.activation(self.lin_graph1(graph_z)))
        graph_l2 = self.dropout_graph3(self.lin_graph2(graph_l1))

        new_graph_rep = self.norm_graph2(graph_z + graph_l2)

        return new_node_reps, new_edge_reps, new_graph_rep

class ZeroInputLin(nn.Module):
    """ Build a linear transform which takes no input by just returning a learned bias term
    """

    def __init__(self, out_size):
        super().__init__()
        self.emb = torch.nn.Embedding(1, out_size)

    def forward(self, x):
        batch_size = x.shape[0]

        return self.emb.weight.expand(batch_size, -1)


class GraphTransformer(nn.Module):
    """ Applies GraphAttentionLayers to uncorrupt a partially corrupted graph (diffusion model)

    More specifically applies linear transform on input encoding before applying GraphTransformer layers and then applies a final MLP to predict the de-corrupted graph 
    """
    def __init__(self, n_layers: int, input_dims: dict, hidden_mlp_dims: dict, hidden_dims: dict,
                 output_dims: dict, act_fn_in, act_fn_out, device, use_no_edge_attr=False):

        """ Constructs the GraphTransformerLayers and linear transformation to encode input and linear probe for output

        Currently can support when graph_reps have 0 dimension but not supported if other features have 0-dimensions
            * has strange behavior where on cpu it works fine, but on gpu we need a dedicate work-around that was only implemented for graph_rep

        :param n_layers: number of GraphTransformerLayers to apply
        :type n_layers: int
        :param input_dims: specifies for "node", "edge", "graph" keys the input dimension for each input type
        :type input_dims: dict {str : int}, must contain following keys and no others: {"node", "edge", "graph"}
        :param hidden_mlp_dims: specifies embedding dimension from running the first of 2 consescutive MLP layers, applied on each graph feature type. does not need to be same as `input_dims` values
        :type hidden_mlp_dims: dict {str : int}, must contain following keys and no others: {"node", "edge", "graph"}
        :param hidden_dims: specifies dimensionality hyperparameters for GraphTransformerLayers, specifies the following:

            - **node_emb** - embedding after running the second of 2 consecutive MLP layers applied on node features. This same dimension will be fed into the transformer layers
            - **edge_emb** - embedding after running the second of 2 consecutive MLP layers applied on edge features. This same dimension will be fed into the transformer layers
            - **graph_emb** - embedding after running the second of 2 consecutive MLP layers applied on graph features. This same dimension will be fed into the transformer layers
            - **n_head** - number of heads for multi-head attention
            - **node_ff** - dimension to apply feedforward on nodes
            - **edge_ff** - dimension to apply feedforward on edges
            - **graph_ff** - dimension to apply feedforward on graph, (currently not used at all)
        :type hidden_dims: dict {str: int}, all keys specified for this parameter must be included
        :param output_dims: specifeis for "node", "edge", "graph" keys the output dimension to predict for each output type
        :type output_dims: dict {str: int}, must contain the following keys and no others: {"node", "edge", "graph"}
        :param act_fn_in: activation function to use on MLP for encoding input prior to running transformer layers
        :type act_fn_in: torch.nn.modules.activation
        :param act_fn_out: activation function to use on MLP for decoding output after running transformer layers
        :type act_fn_out: torch.nn.modules.activation
        """
        super().__init__()
        self.n_layers = n_layers
        self.out_dim_node = output_dims['node']
        self.out_dim_edge = output_dims['edge']
        self.out_dim_graph = output_dims['graph']

        self.use_no_edge_attr = use_no_edge_attr
        if use_no_edge_attr:
            self.no_edge_emb = nn.Embedding(1, input_dims['edge'])
        self.self_edge_emb = nn.Embedding(1, input_dims['edge'])

        self.device = device
        

        self.mlp_in_node = nn.Sequential(nn.Linear(input_dims['node'], hidden_mlp_dims['node']), act_fn_in,
                                      nn.Linear(hidden_mlp_dims['node'], hidden_dims['node_emb']), act_fn_in)

        self.mlp_in_edge = nn.Sequential(nn.Linear(input_dims['edge'], hidden_mlp_dims['edge']), act_fn_in,
                                      nn.Linear(hidden_mlp_dims['edge'], hidden_dims['edge_emb']), act_fn_in)

        if input_dims['graph'] == 0:
            self.mlp_in_graph = nn.Sequential(ZeroInputLin(hidden_mlp_dims['graph']), act_fn_in,
                                          nn.Linear(hidden_mlp_dims['graph'], hidden_dims['graph_emb']), act_fn_in)
        else:
            self.mlp_in_graph = nn.Sequential(nn.Linear(input_dims['graph'], hidden_mlp_dims['graph']), act_fn_in,
                                          nn.Linear(hidden_mlp_dims['graph'], hidden_dims['graph_emb']), act_fn_in)

        self.tf_layers = nn.ModuleList([XEyTransformerLayer(node_dim=hidden_dims['node_emb'],
                                                            edge_dim=hidden_dims['edge_emb'],
                                                            graph_dim=hidden_dims['graph_emb'],
                                                            n_head=hidden_dims['n_head'],
                                                            node_ff_dim=hidden_dims['node_ff'],
                                                            edge_ff_dim=hidden_dims['edge_ff'])
                                        for i in range(n_layers)])

        self.mlp_out_node = nn.Sequential(nn.Linear(hidden_dims['node_emb'], hidden_mlp_dims['node']), act_fn_out,
                                       nn.Linear(hidden_mlp_dims['node'], output_dims['node']))

        self.mlp_out_edge = nn.Sequential(nn.Linear(hidden_dims['edge_emb'], hidden_mlp_dims['edge']), act_fn_out,
                                       nn.Linear(hidden_mlp_dims['edge'], output_dims['edge']))

        self.mlp_out_graph = nn.Sequential(nn.Linear(hidden_dims['graph_emb'], hidden_mlp_dims['graph']), act_fn_out,
                                       nn.Linear(hidden_mlp_dims['graph'], output_dims['graph']))

    def _forward(self, node_reps, edge_reps, graph_rep, adj_matrix, node_mask):
        """ Transforms graph using GraphTransformer

        Applies an MLP for node, edge, and graph to get representations which run through multiple attention layers (via XEyTransformerLayer) and takes output and runs those through one more MLP on the output, also applies residual from input to output reps

        :type adj_matrix: torch.tensor [B_batch_size x N_num_nodes x N_num_nodes] bool

        :param node_reps: input node emnbeddings used in GraphTransformer
        :type node_reps: torch.tensor [B_batch_size x N_num_nodes x Dni_dim_input_nodes]
        :param edge_reps: input edge embeddings used in GraphTransformer
        :type edge_reps: torch.tensor [B_batch_size x N_num_nodes x N_num_nodes x Dei_dim_output_edges ]
        :param graph_rep: input graph embedding used in GraphTransformer
        :type graph_rep: torch.tensor [B_batch_size x Dgi_dim_input_graph]
        :param node_mask: binary mask specifies for True which entires are used in the Transformer
        :type node_mask: torch.tensor [B_batch_size x N_num_nodes] bool

        :returns: new_reps after running GraphTransformer stored into GraphBatchContainer with masked nodes/edges, masked after prediction as well
        :rtype: GraphBatchContainer
        """

        b, n = node_reps.shape[0], node_reps.shape[1]

        if self.use_no_edge_attr:
            no_edge_rep = self.no_edge_emb(torch.tensor([0]).to(self.device)).flatten()
            #edge_reps[adj_matrix] = no_edge_rep
            #edge_reps = torch.where(~adj_matrix.unsqueeze(-1), no_edge_rep, edge_reps)

        make_adj_symetric = lambda adj_mat : (adj_mat + adj_mat.transpose(1,2))/2 # for adj_mat of shape [b, n, n, *]

        # build adj mask where digaonals are False, and everyhwere else is True
        diag_mask = torch.eye(n)
        diag_mask = ~diag_mask.type_as(edge_reps).bool()
        diag_mask = diag_mask.unsqueeze(0).unsqueeze(-1).expand(b, -1, -1, -1)

        self_edge_rep = self.self_edge_emb(torch.tensor([0]).to(self.device)).flatten()
        diag_idx = torch.arange(n).to(self.device)

        #edge_reps[:, diag_idx, diag_idx, :] = self_edge_rep

        # We assume only the first K dim of node rep is being predicted, i.e. first K dim may be atom type, wheras rest is valence, eigenvec etc. So only the atom type is actually predicted, the rest are used for input
        #node_residual = node_reps[..., :self.out_dim_node]
        #edge_residual = edge_reps[..., :self.out_dim_edge]
        #graph_residual = graph_rep[..., :self.out_dim_graph]

        # when graph rep is shape [B x 0] and is run through a neural network that transforms (0->D), we get new shape [D] instead of [B x D], so we broadcast the D-dims up for B batch entries
        fix_shape = lambda graph_rep: graph_rep if graph_rep.dim() > 1 else graph_rep.unsqueeze(0).expand(b,-1)

        # applies encoding MLP
        mask_graph = GraphBatchContainer(
            node_reps=self.mlp_in_node(node_reps),
            edge_reps=make_adj_symetric(self.mlp_in_edge(edge_reps)),
            graph_rep=fix_shape(self.mlp_in_graph(graph_rep))
        ).mask(node_mask)

        node_reps, edge_reps, graph_rep = mask_graph.node_reps, mask_graph.edge_reps, mask_graph.graph_rep

        # run transformer layers
        for layer in self.tf_layers: 
            node_reps, edge_reps, graph_rep = layer(node_reps, edge_reps, graph_rep, node_mask)

        # run mlp on each component
        node_reps = self.mlp_out_node(node_reps)
        edge_reps = self.mlp_out_edge(edge_reps)
        graph_rep = self.mlp_out_graph(graph_rep)

        # reisual for each, we assume only K output dim resisual with K input part
        #node_reps = node_residual + node_reps
        #edge_reps = edge_residual + edge_reps
        #graph_rep = graph_residual + graph_rep

        edge_reps = edge_reps * diag_mask
        edge_reps = make_adj_symetric(edge_reps)

        return GraphBatchContainer(
            node_reps=node_reps,
            edge_reps=edge_reps,
            graph_rep=graph_rep
        ).mask(node_mask)

    def forward(self, mol_batch, graph_rep):

        dgl_batch = mol_batch.dgl_batch
        B_batch_size = dgl_batch.batch_size
        N_num_nodes = dgl_batch.ndata['h'].shape[0]
        num_nodes_per_mol = dgl_batch.batch_num_nodes()
        num_edges_per_mol = dgl_batch.batch_num_edges()
    
        De_edge_dims = dgl_batch.edata['h'].shape[1]

        split_node_reps = torch.split(dgl_batch.ndata['h'], tuple(num_nodes_per_mol.cpu().detach().numpy().tolist()))
        node_reps = pad_sequence(split_node_reps, batch_first=True, padding_value=0.0)
        split_node_pad = torch.split(torch.ones(N_num_nodes).to(torch.bool).to(self.device), tuple(num_nodes_per_mol.cpu().detach().numpy().tolist())) 
        node_mask = pad_sequence(split_node_pad, batch_first=True, padding_value=False)



        batch_i_list = torch.repeat_interleave(torch.arange(B_batch_size).to(self.device), num_edges_per_mol)
        i_list, j_list = dgl_batch.edges()
        i_list, j_list = i_list.to(torch.long), j_list.to(torch.long)

        adj_matrix = torch.zeros(B_batch_size, node_reps.shape[1], node_reps.shape[1]).to(torch.bool).to(self.device)
        #adj_matrix[batch_i_list, i_list, j_list] = True

        edge_reps = torch.zeros(B_batch_size, node_reps.shape[1], node_reps.shape[1], De_edge_dims).to(self.device)
        #edge_reps[batch_i_list, i_list, j_list, :] = dgl_batch.edata['h']
        

        #TODO run fowrad
        pred_graph = self._forward(node_reps, edge_reps, graph_rep, adj_matrix, node_mask)

        node_reps, edge_reps, graph_rep = pred_graph.node_reps, pred_graph.edge_reps, pred_graph.graph_rep

        node_reps = node_reps[node_mask]
        edge_reps = edge_reps[batch_i_list, i_list, j_list, :]
        
        return node_reps
        #return node_reps, edge_reps, graph_rep

        # TODO: handle in constructor dual case (1) have a no-edge embedding (2) restrict attention locally to only no-edges
