## Analysis scripts used for the analysis or 2024 test beam data

TBAna_Electrons.py and TBAna_Had.py are used to study the electromagnetic and hadronic performances of the 2024 DRAGO prototype.
They output a number of plots showing different variables and energy dependences, for example considering energy barycentre / timing / spatial distribution asymmetries.
Usage:
```
    python3 TBAna_Electrons.py
```
In the first few lines of each script, the input folder path should be changed, depending on the location of the files to be used in the analysis.
Both files also produce a file called DRcaloData.csv, which contains energy response parameters of the calorimeter. This is read by the third file called TBAna_Plot.py that produced linearity and energy resolution plots.
It can be run with 
``` python3 TBAna_Plot.py --particle=Electrons/Pions
```

The file TowerResponseOverY.py loops over all towers in the calorimeter and takes the profile of the observed energy (S and C channels) over the Y coordinate given by the delay wire chambers.
Because of the strange observed energy distribution, it was tried to only take a very small coordinate range for the equalisation and calibration of the PMTs. 
For each tower, the observed ADC peak is taken from the selected events in that Y coordinate range, corresponding to events that should ideally be in the centre of the tower.


The file Tower00Profile.py plots the same energy profiles over both Y and X coordinates, for the position scan runs in the central tower.