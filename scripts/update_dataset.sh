#!/bin/bash
# script to update the dataset
# it will rsync the data from the server to the local machine
# assuming that the ceph disk is mounted on /mnt/cppm_fs_dispers

rsync -avz --delete --progress mardec.in2p3.fr:/datadec/cppm/sauniere/PSFCraft /mnt/cppm_fs_dispers/data/
rsync -avz --delete --progress mardec.in2p3.fr:/datadec/cppm/sauniere/PSFZerNet /mnt/cppm_fs_dispers/data/
