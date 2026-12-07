"""Deterministic synthetic fixtures. Upload contents are never read or parsed."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from demo_flow import model_config


@dataclass
class PreviewPatient:
    name: str
    signal: np.ndarray
    fs: float
    leads: list[str]
    units: list[str]
    duration: int


def make_patient(filenames=(), seconds=60):
    fs = 250.
    seconds = int(seconds)
    names = list(filenames) or ['patient-preview.hea', 'patient-preview.dat']
    name = Path(next((f for f in names if f.lower().endswith('.hea')), names[0])).stem
    t = np.arange(int(seconds * fs)) / fs
    times = np.arange(.8, seconds - .5, .78)
    peaks = np.round(times * fs).astype(int)
    signal = .018 * np.sin(t * 2.1) + .006 * np.sin(t * 17)
    for beat in times:
        signal += (.94 * np.exp(-.5 * ((t-beat)/.012)**2)
                   -.18 * np.exp(-.5 * ((t-beat+.028)/.009)**2)
                   -.24 * np.exp(-.5 * ((t-beat-.029)/.014)**2)
                   +.15 * np.exp(-.5 * ((t-beat-.18)/.05)**2))
    record = PreviewPatient(name, signal.astype(np.float32)[:, None], fs, ['II'], ['mV'], seconds)
    table = pd.DataFrame({'Nhịp': np.arange(1,len(peaks)+1), 'Mẫu': peaks,
                          'Thời gian (s)': peaks/fs, 'RR (ms)': np.r_[np.nan, np.diff(peaks)/fs*1000]})
    return record, {'peaks': peaks, 'table': table}, names


def make_report(record, detection, config=None):
    config = dict(config or model_config())
    labels = ['N','N','N','S','N','N','V','N','N','F','N','Q']
    rows=[]
    for i, peak in enumerate(detection['peaks']):
        rows.append({'beat':i+1,'sample':int(peak),'time_s':float(peak/record.fs),
                     'prediction':labels[i%len(labels)],'probability':.9,'preview':True})
    # Values only illustrate the tables and never describe model performance.
    epochs = min(int(config['epochs']), 6)
    history=[{'epoch':i+1,'ce_loss':round(1.2/(i+1),3),
              'coral_loss':round(.08/(i+1),3) if config['coral_enabled'] and i >= config['coral_warmup_epochs'] else 0.,
              'preview':True} for i in range(epochs)]
    return {'preview':True,'data_kind':'synthetic','training_executed':False,
            'target_record':record.name,'target_duration_seconds':record.duration,
            'target_beats':len(rows),'predictions':rows,'history':history,'config':config,
            'weights_persisted':False}
