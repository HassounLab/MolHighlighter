import torch

class NodeLevelBCELoss:

    def __init__(self, loss_weight):
        self.loss_weight = loss_weight
        self.loss = torch.nn.BCELoss(reduction='none')

    def __call__(self, ref_mol_batch, pred, labels):
        # pred/gt : [T_total_atoms x 1]

        num_nodes_per_mol = ref_mol_batch.dgl_batch.batch_num_nodes()

        bce_loss = self.loss(pred, labels)
        bce_loss = (1/num_nodes_per_mol.repeat_interleave(num_nodes_per_mol)) * bce_loss

        #######################################################################################
        """
        ALPHA = 0.5

        total_labels = len(labels)
        num_positives = torch.sum(labels)
        num_negatives = total_labels - num_positives

        if num_positives > 0 and num_negatives > 0:
            pos_weight = 1/(num_positives ** ALPHA)
            neg_weight = 1/(num_negatives ** ALPHA)
            norm = num_positives/total_labels * pos_weight + num_negatives/total_labels * neg_weight
            pos_weight = pos_weight / norm
            neg_weight = neg_weight / norm

            bce_loss = ( (labels > 0.5) * pos_weight + (labels < 0.5) * neg_weight  )  * bce_loss
        """
        #######################################################################################

        bce_loss = torch.sum(bce_loss)
        bce_loss = bce_loss/len(num_nodes_per_mol)

        return bce_loss, bce_loss * self.loss_weight

class RankingLoss:

    def __init__(self, loss_weight, device):
        self.loss_weight = loss_weight
        self.device = device

    def _batch_sum(self, data, batch_size):
        cum_sizes = torch.cumsum(batch_size, dim=0)
        cum_sum_data = torch.cumsum(data, dim=0)
        cum_sum_per_sample =  cum_sum_data[cum_sizes-1]
        cum_sum_per_sample[cum_sizes-1 < 0] = 0
        cum_sum_per_sample = torch.concat([torch.tensor([0]).to(self.device), cum_sum_per_sample])

        res = cum_sum_per_sample[1:] - cum_sum_per_sample[:-1]

        return res
        

    def __call__(self, ref_mol_batch, pred, labels):
        # contrastive over negatives

        num_pos = self._batch_sum(labels, ref_mol_batch.dgl_batch.batch_num_nodes()).to(torch.long)
        num_neg = self._batch_sum(1-labels, ref_mol_batch.dgl_batch.batch_num_nodes()).to(torch.long)

        if torch.all(num_neg == 0) or torch.all(num_pos == 0):
            return torch.tensor(0).to(self.device), torch.tensor(0).to(self.device)

        exp_scores = torch.exp(pred)

        negatives_scores = exp_scores[labels < 0.5]
        negatives_scores = self._batch_sum(negatives_scores, num_neg)
        negatives_scores = negatives_scores.repeat_interleave(num_pos)

        valid_neg_mask = (num_neg > 0).repeat_interleave(num_pos)

        per_pos_score = -( pred[labels > 0.5][valid_neg_mask] - torch.log(negatives_scores[valid_neg_mask] + exp_scores[labels > 0.5][valid_neg_mask]) )
        loss = torch.sum(self._batch_sum(per_pos_score, num_pos[num_neg > 0]))/torch.sum( (num_neg > 0) & (num_pos > 0) )


        return loss, loss * self.loss_weight
        
        


        # positives: cum sum 
        
        #1) get num negatives per sample
        #2) get flattened list of negative scores
        #3) get cumsum of negatives subtract from prior losses
        #4) mask to get negatives per sample
        #5) repeat for each positive
        #6) contrastive loss after masking by 0 repeats

        """
        # get positive indicies, negative indicies calculate the loss per positive elements, replace negatives with 0
        # indicies: ues repeat_interleave
        # use sum divide by num as before to get graph level losses

        # get num positives per sample
        # get num negatives per sample
        # positive idx repeat by negatives
        # repeat each negative but in opposite fashion by positives?
        # repeat interleave, for each negative

        pass

        # 1) for each positive pick a random negative in the same batch
        # 2) when none are available, set loss to 0 for that batch
        # 3) average across all entries in the batch
        """
