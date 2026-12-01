import os
from collections import OrderedDict
from datetime import datetime
import json
import re
import glob


_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
_WORKSPACE_ROOT = os.path.dirname(_REPO_ROOT)


def _resolve_data_path(path):
    return os.path.abspath(os.path.expanduser(path))


def get_timestamp():
    return datetime.now().strftime('_%y%m%d_%H%M%S')


def parse(opt_path, is_train=True):


    json_str = ''
    with open(opt_path, 'r') as f:
        for line in f:
            line = line.split('//')[0] + '\n'
            json_str += line


    opt = json.loads(json_str, object_pairs_hook=OrderedDict)

    opt['opt_path'] = opt_path
    opt['is_train'] = is_train


    if 'merge_bn' not in opt:
        opt['merge_bn'] = False
        opt['merge_bn_startpoint'] = -1

    if 'scale' not in opt:
        opt['scale'] = 1


    for phase, dataset in opt['datasets'].items():
        phase = phase.split('_')[0]
        dataset['phase'] = phase
        dataset['scale'] = opt['scale']
        dataset['n_channels'] = opt['n_channels']
        for key, value in dataset.items():
            if key.startswith('dataroot_') and value is not None:
                dataset[key] = _resolve_data_path(value)


    opt['path']['root'] = os.path.expanduser(opt['path'].get('root') or 'checkpoint')
    for key, path in opt['path'].items():
        if path and key in opt['path']:
            opt['path'][key] = os.path.expanduser(path)

    path_task = os.path.join(opt['path']['root'], opt['task'])
    opt['path']['task'] = path_task
    opt['path']['log'] = path_task
    opt['path']['options'] = os.path.join(path_task, 'options')

    if is_train:
        opt['path']['models'] = os.path.join(path_task, 'models')
        opt['path']['images'] = os.path.join(path_task, 'images')
    else:
        opt['path']['images'] = os.path.join(path_task, 'test_images')


    opt['netG']['scale'] = opt['scale'] if 'scale' in opt else 1


    gpu_list = ','.join(str(x) for x in opt['gpu_ids'])
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', gpu_list)
    print('export CUDA_VISIBLE_DEVICES=' + gpu_list)


    if 'find_unused_parameters' not in opt:
        opt['find_unused_parameters'] = False
    if 'use_static_graph' not in opt:
        opt['use_static_graph'] = False
    if 'dist' not in opt:
        opt['dist'] = False
    opt['num_gpu'] = len(opt['gpu_ids'])
    print('number of GPUs is: ' + str(opt['num_gpu']))


    if 'F_feature_layer' not in opt['train']:
        opt['train']['F_feature_layer'] = 34
    if 'F_weights' not in opt['train']:
        opt['train']['F_weights'] = 1.0
    if 'F_lossfn_type' not in opt['train']:
        opt['train']['F_lossfn_type'] = 'l1'
    if 'F_use_input_norm' not in opt['train']:
        opt['train']['F_use_input_norm'] = True
    if 'F_use_range_norm' not in opt['train']:
        opt['train']['F_use_range_norm'] = False


    if 'G_optimizer_type' not in opt['train']:
        opt['train']['G_optimizer_type'] = "adam"
    if 'G_optimizer_betas' not in opt['train']:
        opt['train']['G_optimizer_betas'] = [0.9,0.999]
    if 'G_scheduler_restart_weights' not in opt['train']:
        opt['train']['G_scheduler_restart_weights'] = 1
    if 'G_optimizer_wd' not in opt['train']:
        opt['train']['G_optimizer_wd'] = 0
    if 'G_optimizer_reuse' not in opt['train']:
        opt['train']['G_optimizer_reuse'] = False
    if 'netD' in opt and 'D_optimizer_reuse' not in opt['train']:
        opt['train']['D_optimizer_reuse'] = False


    if 'G_param_strict' not in opt['train']:
        opt['train']['G_param_strict'] = True
    if 'netD' in opt and 'D_param_strict' not in opt['train']:
        opt['train']['D_param_strict'] = True
    if 'E_param_strict' not in opt['train']:
        opt['train']['E_param_strict'] = True


    if 'E_decay' not in opt['train']:
        opt['train']['E_decay'] = 0
    if 'amp_enable' not in opt['train']:
        opt['train']['amp_enable'] = opt['train'].get('amp', False)
    if 'amp' not in opt['train']:
        opt['train']['amp'] = opt['train']['amp_enable']
    if 'amp_dtype' not in opt['train']:
        opt['train']['amp_dtype'] = 'bf16'


    if 'netD' in opt:
        if 'net_type' not in opt['netD']:
            opt['netD']['net_type'] = 'discriminator_patchgan'
        if 'in_nc' not in opt['netD']:
            opt['netD']['in_nc'] = 3
        if 'base_nc' not in opt['netD']:
            opt['netD']['base_nc'] = 64
        if 'n_layers' not in opt['netD']:
            opt['netD']['n_layers'] = 3
        if 'norm_type' not in opt['netD']:
            opt['netD']['norm_type'] = 'spectral'


    return opt


def get_dataloader_runtime_kwargs(dataset_opt, num_workers, pin_memory_default=True):
    kwargs = {'pin_memory': dataset_opt.get('pin_memory', pin_memory_default)}

    if num_workers > 0:
        kwargs['persistent_workers'] = bool(dataset_opt.get('persistent_workers', True))
        prefetch_factor = dataset_opt.get('prefetch_factor')
        if prefetch_factor is not None:
            kwargs['prefetch_factor'] = int(prefetch_factor)

    return kwargs


def find_last_checkpoint(save_dir, net_type='G', pretrained_path=None):


    file_list = glob.glob(os.path.join(save_dir, '*_{}.pth'.format(net_type)))
    if file_list:
        iter_exist = []
        for file_ in file_list:
            iter_current = re.findall(r"(\d+)_{}.pth".format(net_type), file_)
            iter_exist.append(int(iter_current[0]))
        init_iter = max(iter_exist)
        init_path = os.path.join(save_dir, '{}_{}.pth'.format(init_iter, net_type))
    else:
        init_path = pretrained_path
        init_iter = 0
        if pretrained_path:
            pretrained_name = os.path.basename(pretrained_path)
            pretrained_match = re.search(
                r"(\d+)_{}\.pth$".format(re.escape(net_type)), pretrained_name)
            if pretrained_match:
                init_iter = int(pretrained_match.group(1))
    return init_iter, init_path


def save(opt):
    opt_path = opt['opt_path']
    opt_path_copy = opt['path']['options']
    dirname, filename_ext = os.path.split(opt_path)
    filename, ext = os.path.splitext(filename_ext)
    dump_path = os.path.join(opt_path_copy, filename+get_timestamp()+ext)
    with open(dump_path, 'w') as dump_file:
        json.dump(opt, dump_file, indent=2)


def dict2str(opt, indent_l=1):
    msg = ''
    for k, v in opt.items():
        if isinstance(v, dict):
            msg += ' ' * (indent_l * 2) + k + ':[\n'
            msg += dict2str(v, indent_l + 1)
            msg += ' ' * (indent_l * 2) + ']\n'
        else:
            msg += ' ' * (indent_l * 2) + k + ': ' + str(v) + '\n'
    return msg


def dict_to_nonedict(opt):
    if isinstance(opt, dict):
        new_opt = dict()
        for key, sub_opt in opt.items():
            new_opt[key] = dict_to_nonedict(sub_opt)
        return NoneDict(**new_opt)
    elif isinstance(opt, list):
        return [dict_to_nonedict(sub_opt) for sub_opt in opt]
    else:
        return opt


class NoneDict(dict):
    def __missing__(self, key):
        return None
