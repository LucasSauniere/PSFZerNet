# PSFZerNet : Python Module for aberrated Point Spread Function (PSF) Recognition

## Overview

**psfzernet** is a Python module designed to facilitate Point Spread Function (PSF) analysis. With this module employing machine learning, the idea is to obtain an idea on the WFE using Zernike Polynomials. Whether you're working with optical systems, astronomical data, or any field requiring precise image analysis, psfzernet provides an intuitive and versatile toolkit. It allows you to create, modify, analyze, and visualize machine learning models for applications on PSFs.

![image info](images/Classifier_Images.png)

## Features

- **PSF Extraction**: Obtain Zernike coefficients from an image of a PSF.

## Getting Started

In waiting we setup the package build of PSFZernet. You can simply clone the repository:
```bash
git clone git@gitlab.in2p3.fr:dispers/psfzernet.git
cd psfzernet
```

Prepare the environment see the [environnement README](./env/README.md).

And run the notebook in place.

## PSFZerNet Data

The code is using the enviromnet variable `PSFZERNET_DATA_PATH` to load or save the dataset, the models ...
You can set it up in your `.bashrc` or `.bash_profile` file or export it in the terminal before running the code:

```bash
export PSFZERNET_DATA_PATH=/path/to/your/data
```

Or set it in python:

```python
import os
os.environ['PSFZERNET_DATA_PATH'] = '/path/to/your/data'
```

On DISPERS computers, including the CPPM GPU platform, the data is stored in `/mnt/cppm_fs_dispers/data/`.

## Collaborate with your team

- [ ] [Invite team members and collaborators](https://docs.gitlab.com/ee/user/project/members/)
- [ ] [Create a new merge request](https://docs.gitlab.com/ee/user/project/merge_requests/creating_merge_requests.html)
- [ ] [Automatically close issues from merge requests](https://docs.gitlab.com/ee/user/project/issues/managing_issues.html#closing-issues-automatically)
- [ ] [Enable merge request approvals](https://docs.gitlab.com/ee/user/project/merge_requests/approvals/)
- [ ] [Set auto-merge](https://docs.gitlab.com/ee/user/project/merge_requests/merge_when_pipeline_succeeds.html)

## Test and Deploy

Use the built-in continuous integration in GitLab.

- [ ] [Get started with GitLab CI/CD](https://docs.gitlab.com/ee/ci/quick_start/index.html)
- [ ] [Analyze your code for known vulnerabilities with Static Application Security Testing(SAST)](https://docs.gitlab.com/ee/user/application_security/sast/)
- [ ] [Deploy to Kubernetes, Amazon EC2, or Amazon ECS using Auto Deploy](https://docs.gitlab.com/ee/topics/autodevops/requirements.html)
- [ ] [Use pull-based deployments for improved Kubernetes management](https://docs.gitlab.com/ee/user/clusters/agent/)
- [ ] [Set up protected environments](https://docs.gitlab.com/ee/ci/environments/protected_environments.html)

***

# Editing this README

When you're ready to make this README your own, just edit this file and use the handy template below (or feel free to structure it however you want - this is just a starting point!). Thank you to [makeareadme.com](https://www.makeareadme.com/) for this template.

## Suggestions for a good README
Every project is different, so consider which of these sections apply to yours. The sections used in the template are suggestions for most open source projects. Also keep in mind that while a README can be too long and detailed, too long is better than too short. If you think your README is too long, consider utilizing another form of documentation rather than cutting out information.

## Support
Tell people where they can go to for help. It can be any combination of an issue tracker, a chat room, an email address, etc.

## Roadmap
If you have ideas for releases in the future, it is a good idea to list them in the README.

## Contributing
State if you are open to contributions and what your requirements are for accepting them.

For people who want to make changes to your project, it's helpful to have some documentation on how to get started. Perhaps there is a script that they should run or some environment variables that they need to set. Make these steps explicit. These instructions could also be useful to your future self.

You can also document commands to lint the code or run tests. These steps help to ensure high code quality and reduce the likelihood that the changes inadvertently break something. Having instructions for running tests is especially helpful if it requires external setup, such as starting a Selenium server for testing in a browser.

## Authors and acknowledgment
Show your appreciation to those who have contributed to the project.

## License
For open source projects, say how it is licensed.

## Project status
If you have run out of energy or time for your project, put a note at the top of the README saying that development has slowed down or stopped completely. Someone may choose to fork your project or volunteer to step in as a maintainer or owner, allowing your project to keep going. You can also make an explicit request for maintainers.

