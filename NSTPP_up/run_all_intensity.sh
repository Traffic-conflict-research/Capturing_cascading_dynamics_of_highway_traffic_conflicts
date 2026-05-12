#!/bin/bash
set -e

python compute_intensity.py --name_data ACT_1 --data_path "./Data/Highway_diverging_ACT_1.npz"
python compute_intensity.py --name_data ACT_1.5 --data_path "./Data/Highway_diverging_ACT_1.5.npz"
python compute_intensity.py --name_data ACT_2 --data_path "./Data/Highway_diverging_ACT_2.npz"


python compute_intensity.py --name_data PSD_0.3 --data_path "./Data/Highway_diverging_PSD_0.3.npz"
python compute_intensity.py --name_data PSD_0.4 --data_path "./Data/Highway_diverging_PSD_0.4.npz"
python compute_intensity.py --name_data PSD_0.5 --data_path "./Data/Highway_diverging_PSD_0.5.npz"


python compute_intensity.py --name_data DRAC_0.5 --data_path "./Data/Highway_diverging_DRAC_0.5.npz"
python compute_intensity.py --name_data DRAC_1 --data_path "./Data/Highway_diverging_DRAC_1.npz"
python compute_intensity.py --name_data DRAC_1.5 --data_path "./Data/Highway_diverging_DRAC_1.5.npz"

