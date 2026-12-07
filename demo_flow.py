"""UI configuration. Model selection configures the preview, never a real trainer."""
DEMO_SECONDS = (30, 60)
MODELS = {
    'M1': {'name': 'Cơ sở', 'rr': False, 'coral': False,
           'description': 'Học hình thái nhịp từ dạng sóng ECG và phổ STFT.'},
    'M2': {'name': 'RR', 'rr': True, 'coral': False,
           'description': 'Bổ sung bốn đặc trưng RR chuẩn hóa vào mô hình cơ sở.'},
    'M3': {'name': 'CORAL', 'rr': False, 'coral': True,
           'description': 'Căn chỉnh đặc trưng nguồn và đích bằng Deep CORAL.'},
    'M4': {'name': 'RR + CORAL', 'rr': True, 'coral': True,
           'description': 'Kết hợp thông tin nhịp RR chuẩn hóa và căn chỉnh Deep CORAL.'},
}
TRAIN_CONFIG = {'epochs': 30, 'batch_size': 32, 'device': 'auto', 'lr': 0.0001,
                'coral_weight': 0.05, 'steps_per_epoch': 64, 'source_per_patient': 64,
                'validation_per_patient': 32, 'seed': 2026, 'split_seed': 42,
                'coral_warmup_epochs': 5, 'coral_ramp_epochs': 10, 'ema_alpha': 0.9,
                'scheduler_step': 5, 'scheduler_gamma': 0.9, 'model': 'M4',
                'rr_enabled': True, 'coral_enabled': True}


def model_config(model='M4'):
    spec = MODELS[model]
    return {**TRAIN_CONFIG, 'model': model, 'rr_enabled': spec['rr'],
            'coral_enabled': spec['coral'],
            'coral_weight': TRAIN_CONFIG['coral_weight'] if spec['coral'] else 0.0}
