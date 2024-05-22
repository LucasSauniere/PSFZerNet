#!/bin/bash
# script to update the yml file with the full list of the packages installed
# it will create a yml file with the system kernel and the gpu driver version
# it will also create a conda lock file
#
# usage: . scripts/update_env_yml.sh
#

# varaiable to get system kernel
SYSTEM=$(uname -r)
# test if gpu is available
if [ -n "$(lspci | grep -i VGA | grep -i nvidia)" ] && [ -n "$(which nvidia-smi)" ] && [ -n "$(which nvcc)" ]; then
    # variable to get nvidia driver version
    # if multiple gpus are available, it will get the first gpu driver version
    GPU="_nv$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1)"
elif [ -n "$(lspci | grep -i VGA | grep -i amd)" ] && [ -n "$(which rocm-smi)" ]; then
    # idem for amd (not tested)
    GPU="_amd$(lspci | grep -i amd | awk '{print $6}')"
elif [ -n "$(lspci | grep -i VGA | grep -i intel)" ] && [ -n "$(which oneapi-cli)" ]; then
    # idem for intel (not tested)
    GPU="_int$(lspci | grep -i intel | awk '{print $6}')"
else
    GPU=""
fi

# create the yml file with the full list of the packages installed
micromamba env export > psfzernet_${SYSTEM}${GPU}.yml
# remove the first line (name of the environment)
sed -i '1d' psfzernet_${SYSTEM}${GPU}.yml
# add pip with the version of the packages
echo "- pip:" >> psfzernet_${SYSTEM}${GPU}.yml
# get the list of the packages installed with pip and remove the conda packages and insert tabulation and dash
pip freeze | grep -v "conda" > pip.list
cat pip.list | sed 's/^/  - /' >> psfzernet_${SYSTEM}${GPU}.yml

# conda lock can not be used with the full list of the packages
# so we will create a conda lock file only from the explicit installed the packages
# create the yml file with the explicit list of the packages installed with conda-like
micromamba env export --from-history > psfzernet.yml
sed -i '1d' psfzernet.yml
# add pip with the version of the packages but only for the package listed in requirements.txt
echo "- pip:" >> psfzernet.yml
# loop over the packages listed in requirements.txt
while read line; do
    cat pip.list | grep $line | sed 's/^/  - /' >> psfzernet.yml
done < requirements.txt
rm pip.list

# create the conda lock file
# check if the varaible contains nv
if [ -n "$(echo $GPU | grep nv)" ]; then
    # get cuda version
    CUDA=$(nvcc --version | grep "release" | awk '{print $5}' | sed 's/,//')
    conda-lock -f psfzernet.yml -p linux-64 -p osx-64 -p osx-arm64 --with-cuda $CUDA
    mv conda-lock.yml conda-lock_cuda${CUDA}.lock
# if the GPU is amd specify the rocm version and rename the conda lock file
# (not tested)
elif [ -n "$(echo $GPU | grep amd)" ]; then
    # get rocm version
    ROCM=$(rocm-smi --version | awk '{print $3}')
    conda-lock -f psfzernet.yml -p linux-64 -p osx-64 -p osx-arm64 --with-rocm $ROCM
    mv conda-lock.yml conda-lock_rocm${ROCM}.lock
# if the GPU is intel specify the oneapi version and rename the conda lock file
# (not tested)
elif [ -n "$(echo $GPU | grep int)" ]; then
    # get oneapi version
    ONEAPI=$(oneapi-cli --version | awk '{print $3}')
    conda-lock -f psfzernet.yml -p linux-64 -p osx-64 -p osx-arm64 --with-oneapi $ONEAPI
    mv conda-lock.yml conda-lock_oneapi${ONEAPI}.lock
# if no GPU is available rename the conda lock file (test if var GPU is empty)
else
    conda-lock -f psfzernet.yml -p linux-64 -p osx-64 -p osx-arm64
    mv conda-lock.yml conda-lock.lock
fi

mv psfzernet*.yml ./env/
mv conda-lock*.lock ./env/
