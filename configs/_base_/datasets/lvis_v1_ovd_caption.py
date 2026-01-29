# dataset settings
_base_ = 'mmdet::_base_/datasets/lvis_v1_instance.py'
dataset_type = 'LVISV1Dataset'
data_root = 'data/lvis_v1/'
file_client_args = dict(backend='disk')
branch_field = ['det_batch', 'caption_batch']
det_pipeline = [
    dict(type='LoadImageFromFile', file_client_args=file_client_args),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(
        type='RandomChoiceResize',
        scales=[(1333, 640), (1333, 672), (1333, 704), (1333, 736),
                (1333, 768), (1333, 800)],
        keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    # dict(type='PackDetInputs')
    dict(type='MultiBranch',
         branch_field=branch_field,
         det_batch=dict(type='PackDetInputs'))
]
ovd_pipeline = [
    dict(type='LoadImageFromFile', file_client_args=file_client_args),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='RandomChoiceResize',
        scales=[(1333, 640), (1333, 672), (1333, 704), (1333, 736),
                (1333, 768), (1333, 800)],
        keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    # dict(type='PackDetInputs')
    dict(type='MultiBranch',
         branch_field=branch_field,
         caption_batch=dict(type='PackDetInputs',
                            meta_keys=['img_id', 'img_path', 'ori_shape',
                                       'img_shape', 'scale_factor',
                                       'flip', 'flip_direction', 'captions',
                                       'tags', 'image_ids']
                            )
         )
]
det_dataset = dict(
    type='ClassBalancedDataset',
    oversample_thr=1e-3,
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='lvis_v1_train.json',
        data_prefix=dict(img=''),
        filter_cfg=dict(filter_empty_gt=True, min_size=32),
        pipeline=det_pipeline)
)

ovd_dataset = dict(
    type='LvisCaptionOVDDataset',
    data_root="data/cc3m/",
    ann_file='nouns_train_image_info_6250tags.json',
    data_prefix=dict(img='training/'),
    filter_cfg=dict(filter_empty_gt=False),
    pipeline=ovd_pipeline
)

batch_split = [2, 2]
train_dataloader = dict(
    batch_size=sum(batch_split),
    num_workers=sum(batch_split),
    persistent_workers=True,
    sampler=dict(type='CustomGroupMultiSourceSampler',
                 batch_size=sum(batch_split),
                 source_ratio=batch_split),
    batch_sampler=None,
    dataset=dict(
        _delete_=True,
        type='ConcatDataset',
        datasets=[det_dataset, ovd_dataset])
)

