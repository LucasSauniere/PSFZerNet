from torch.optim.lr_scheduler import CosineAnnealingLR

def get_scheduler(optimizer, T_max=50, eta_min=1e-6):
    return CosineAnnealingLR(optimizer, T_max=T_max, eta_min=eta_min)

"""
  ___               _            _                         
 | _ \___ __ _ _  _(_)_ _ ___ __| |                        
 |   / -_) _` | || | | '_/ -_) _` |                        
 |_|_\___\__, |\_,_|_|_| \___\__,_|_        _   _          
 (_)_ __  _ |_| |___ _ __  ___ _ _| |_ __ _| |_(_)___ _ _  
 | | '  \| '_ \ / -_) '  \/ -_) ' \  _/ _` |  _| / _ \ ' \ 
 |_|_|_|_| .__/_\___|_|_|_\___|_||_\__\__,_|\__|_\___/_||_|
         |_|                                               
"""