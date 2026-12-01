def define_Dataset(dataset_opt):
    dataset_type = dataset_opt['dataset_type'].lower()
    if dataset_type in ['sr', 'super-resolution']:
        from training.data.dataset_sr import DatasetSR as D
    elif dataset_type in ['crossscale-jepa', 'crossscale_jepa', 'cross-scale-jepa']:
        from training.data.dataset_crossscale_jepa import DatasetCrossScaleJEPA as D
    elif dataset_type in [
            'multiscale-srjepa', 'multiscale_srjepa',
            'multi-scale-srjepa']:
        from training.data.dataset_multiscale_srjepa import DatasetMultiScaleSRJEPA as D
    else:
        raise NotImplementedError('Dataset [{:s}] is not found.'.format(dataset_type))

    dataset = D(dataset_opt)
    print('Dataset [{:s} - {:s}] is created.'.format(dataset.__class__.__name__, dataset_opt['name']))
    return dataset
