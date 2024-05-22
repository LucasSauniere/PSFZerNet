#!/bin/bash

source ~/gpu.profile
micromamba activate /share/users/zoubian/env/psfzernet

python /share/users/zoubian/psfzernet/scripts/ZerNet_IR_feedback.py
