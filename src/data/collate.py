import dgl
import torch
from src.data.batch import SpectraBatch, MolBatch, MCSBatch
from src.data.batch import MCSMolBatch
from torch.nn.utils.rnn import pad_sequence

class CollateMolMCS:
    
    def __init__(self):
        pass

    def __call__(self, batch):
        ref_smiles = [curr_entry['ref_smile'] for curr_entry in batch]
        query_smiles = [curr_entry['query_smile'] for curr_entry in batch]

        ref_mol = dgl.batch([curr_entry['ref_mol'] for curr_entry in batch])
        query_mol = dgl.batch([curr_entry['query_mol'] for curr_entry in batch])

        ref_mol_batch = MolBatch(ref_smiles, ref_mol)
        query_mol_batch = MolBatch(query_smiles, query_mol)
           
        return MCSMolBatch(ref_mol_batch, query_mol_batch)



class CollateMCS:
    
    PAD = -1

    def __init__(self):
        pass

    def __call__(self, batch):
        """
        Parameters:
        -----------
        batch : Iterable of dictionaries
        """

        ref_smiles = [curr_entry['ref_smile'] for curr_entry in batch]
        ref_spec_ids = [curr_entry['ref_spec_id'] for curr_entry in batch]
        query_spec_ids = [curr_entry['query_spec_id'] for curr_entry in batch]

        dgl_batch = dgl.batch([curr_entry['ref_mol'] for curr_entry in batch])

        ref_mol_batch = MolBatch(ref_smiles, dgl_batch)

        if 'ref_spec_formulas' in batch[0]:
            for curr_entry in batch:
                break

            ref_mz = [torch.FloatTensor(curr_entry['ref_spec_mz']) for curr_entry in batch]
            ref_intensities = [torch.FloatTensor(curr_entry['ref_spec_intensities']) for curr_entry in batch]
            ref_formulas = [torch.FloatTensor(curr_entry['ref_spec_formulas']) for curr_entry in batch]
            ref_formulas_flare = [torch.FloatTensor(curr_entry['ref_spec_formulas_flare']) for curr_entry in batch]

            ref_mz = pad_sequence(ref_mz, batch_first=True, padding_value=CollateMCS.PAD)
            ref_intensities = pad_sequence(ref_intensities, batch_first=True, padding_value=CollateMCS.PAD)
            ref_formulas = pad_sequence(ref_formulas, batch_first=True, padding_value=CollateMCS.PAD)
            ref_formulas_flare = pad_sequence(ref_formulas_flare, batch_first=True, padding_value=CollateMCS.PAD)

            ref_spec_batch = SpectraBatch(ref_spec_ids, ref_mz, ref_intensities, ref_formulas, ref_formulas_flare)

            query_mz = [torch.FloatTensor(curr_entry['query_spec_mz']) for curr_entry in batch]
            query_intensities = [torch.FloatTensor(curr_entry['query_spec_intensities']) for curr_entry in batch]
            query_formulas = [torch.FloatTensor(curr_entry['query_spec_formulas']) for curr_entry in batch]
            query_formulas_flare = [torch.FloatTensor(curr_entry['query_spec_formulas_flare']) for curr_entry in batch]

            query_mz = pad_sequence(query_mz, batch_first=True, padding_value=CollateMCS.PAD)
            query_intensities = pad_sequence(query_intensities, batch_first=True, padding_value=CollateMCS.PAD)
            query_formulas = pad_sequence(query_formulas, batch_first=True, padding_value=CollateMCS.PAD)
            query_formulas_flare = pad_sequence(query_formulas_flare, batch_first=True, padding_value=CollateMCS.PAD)

            query_spec_batch = SpectraBatch(query_spec_ids, query_mz, query_intensities, query_formulas, query_formulas_flare)
            
        else:
            ref_spec_batch = SpectraBatch(ref_spec_ids)
            query_spec_batch = SpectraBatch(query_spec_ids)

        return MCSBatch(ref_mol_batch, ref_spec_batch, query_spec_batch)
        
