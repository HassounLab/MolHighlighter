For now we are just using the Classification enviornemnt for early experiments

Setup Envirionment:
-------------------

First we create our enviornment from the given yml

```bash
conda env create -f env.yml -p /path/to/env
conda activate /path/to/env
```

Next we install other related dependencies to use FLARE and DreaMS

```bash
pip install "git+ssh://git@github.com/HassounLab/SpectraClassifiers@msgym_setup#egg=massspecgym" --extra-index-url https://download.pytorch.org/whl/cu117 -f https://data.pyg.org/whl/torch-1.13.0+cu117.html
pip install "git+ssh://git@github.com/roman-bushuiev/msml_legacy_architectures.git@main"
pip install "git+ssh://git@github.com/YuanyueLi/SpectralEntropy@a1151cfcd9adc66e46f95fb3b06a660e1b0c9b56#egg=SpectralEntropy"
```

Lastly we include the proejct directory into PYTHONPATH

```bash
EXPORT $PYTHONPATH=<path to proj>

or

setenv PYHTONPATH <path to proj>
```


Data Setup
----------

First download and get data from MS2DeepScore

```bash
python initalize_data.py -i
```

Next is a longer batch run to get the peak subformulas using the algorithm from MIST, you may want to run this in a screen or sbatch

```bash
python initalize_data.py -f
```

Place the processed files into data/ms2deepscore folder, they can be currently found at (/r/hassounlab/tmp\_share/processed)

Run the MCS pair selection

```bash
python initalize_data.py -m
```

Next is a longer batch run to calculate the MCS of each pair up to 10 minute spent per pair,  you may want to run this in a screne or sbatch

```bash
python initalize_data.py -r
```

We construct the processed files for our code

```bash
python initalize_data.py -b
```

Building Dreams Embeddings
--------------------------

We pre-construct the frozen dreams embeddings into a file which we load from in our code, we can construct the emebdding as follows:


```bash
python initalize_data.py -d
```

This will create a ms2deepscore\_dreams\_emb.pkl file, this contains the DreaMS representations and the path to this file must be added to the config, under "dreams\_emb\_path"

Running FLARE
-------------
Before FLARE can be run we first need to setup the normalization constants for FLARE using:

```bash
python initalize_data.py -l
```

This will produce a list of elements and list of numbers, you will need to edit the following:

1) config\_train\_flare.yaml under element\_list to match the given list of elements
2) config\_test\_flare.yaml under element\_list to match the given list of elements
3) flare/definitions.py under CHEM\_ELEMS\_SMALL, to match given list of elements
4) flare/definitions.py under MSGYM\_FORMULA\_VECTOR\_NORM to match list of numbers given

FLARE can be trained on the MS2DeepScore as follows:

```bash
python flare/train.py --param_pth config_train_flare.yaml
```

Next FLARE can be run to get peak-atom scores by first modifying config\_test\_flare.yaml, to match checkpoint of the last training run, the name of this will match the run\_name field of the config\_train\_flare.yaml you used to train. Use the checkpoint which specifies the training loss, since FLARE usese the model with lowest training loss.

This checkpoint is also used to update the config.yaml under field 'flare\_ckpt\_path'

```bash
python flare/test.py --param_pth config_test_flare.yaml
```

This will produce in results a new experiments folder, with corresponding name in config\_test\_flare.yaml under run\_name field. Inside a file called 'peak\_atom\_scores.pkl' contains the peak-atom scores, take note of this you will need to update config.yaml under 'flare\_pair\_scores' to this file

Training models
---------------

If you have not run initalize.py with -l flag, do so before training the main model

```bash
python initalize_data.py -l
```

Model hyperparameters can be adjusted by modifying the config.yaml and running training as:

```bash
python initalize_data.py -l
python train.py
```

This saves the model training under results

Testing models
--------------

Edit the config.yaml, with a new name and checkpoint that matches the previously trained model

Model test is run as follows:

```bash
python test.py
```

This produces the results under the results folder, a file named 'preds.pkl' will contain a dictionary mapping (ref\_smile, ref\_spec\_id, query\_spec\_id) to a vector of predicted atom probabilities that the atom is part of the MCS

Evaluation
-----------

Evaluation is given in notebooks 

