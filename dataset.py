import numpy as np


def load_dtu_subjects(args):
    all_windows = []
    all_labels = []
    for sid in range(1, args.subject_number + 1):
        raw_eeg, raw_labels = load_subject_raw(args, sid)
        windows, labels = segment_windows(args, raw_eeg, raw_labels)
        windows = windows.transpose(0, 2, 1)
        all_windows.append(windows)
        all_labels.append(labels)
    return all_windows, all_labels


def load_subject_raw(args, sub_id):
    data_file = args.data_path + "s" + str(sub_id) + "_data.npy"
    label_file = args.label_path + "s" + str(sub_id) + "_label.npy"
    eeg_data = np.load(data_file)
    label_data = np.load(label_file)
    print("Loaded DTU subject:", sub_id)
    return eeg_data, label_data


def segment_windows(args, trial_eegs, trial_labels):
    stride = int(args.window_lap)
    seg_eegs = []
    seg_labels = []

    for m in range(len(trial_labels)):
        eeg = np.asarray(trial_eegs[m])
        y_val = int(trial_labels[m])
        y_val = y_val - 1 if y_val >= 1 else y_val

        if eeg.shape[1] > args.eeg_channel:
            eeg = eeg[:, :args.eeg_channel]

        win_list = []
        lab_list = []
        for t in range(0, eeg.shape[0] - args.win_len + 1, stride):
            win_list.append(eeg[t:t + args.win_len, :])
            lab_list.append(y_val)

        if len(win_list) > 0:
            seg_eegs.append(np.array(win_list))
            seg_labels.append(np.array(lab_list, dtype=np.int64))

    if len(seg_eegs) == 0:
        return (
            np.empty((0, args.win_len, args.eeg_channel)),
            np.empty((0, 1), dtype=np.int64),
        )

    eeg_out = np.concatenate(seg_eegs, axis=0)
    label_out = np.concatenate(seg_labels, axis=0).reshape(-1, 1).astype(np.int64)
    return eeg_out, label_out
