from rdkit.Chem import Draw
from io import BytesIO
from PIL import Image
import numpy as np


def mol_color_img(mol, highlight_atoms, highlight_bonds, atom_color, bond_color, size):
    drawer = Draw.rdMolDraw2D.MolDraw2DCairo(*size)

    atom_color = {i:atom_color for i in highlight_atoms}
    bond_color = {i:bond_color for i in highlight_bonds}
    
    drawer.DrawMolecule(
        mol,
        highlightAtoms=highlight_atoms,
        highlightAtomColors=atom_color,
        highlightBonds=highlight_bonds,
        highlightBondColors=bond_color
    )
    drawer.FinishDrawing()
    
    # Display directly in notebook
    img_bytes = drawer.GetDrawingText()
    pil_img = Image.open(BytesIO(img_bytes)).convert("RGB")
    
    # Convert to NumPy array
    img_array = np.array(pil_img)
    return img_array
