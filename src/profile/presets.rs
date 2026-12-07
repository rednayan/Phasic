//! Built-in starter [`DatasetProfile`] presets for common public datasets and headsets.

use crate::recipe::{ChannelSetupStep, RenameRule, RetypeRule};
use crate::signal::ChannelKind;
use super::{CapTemplate, DatasetProfile, ReferenceKind, PROFILE_VERSION};

/// Descriptor for one built-in preset.
pub struct PresetEntry {
    pub id:    &'static str,
    pub build: fn() -> DatasetProfile,
}

pub const PRESETS: &[PresetEntry] = &[
    PresetEntry { id: "generic-1020",  build: generic_1020 },
    PresetEntry { id: "sleep-edf",     build: sleep_edf },
    PresetEntry { id: "chb-mit",       build: chb_mit },
    PresetEntry { id: "muse-4ch",      build: muse_4ch },
    PresetEntry { id: "biosemi-32",    build: biosemi_32 },
    PresetEntry { id: "openbci-cyton", build: openbci_cyton },
];

/// All built-in presets in display order as `(id, DatasetProfile)`.
pub fn builtin() -> Vec<(&'static str, DatasetProfile)> {
    PRESETS.iter().map(|e| (e.id, (e.build)())).collect()
}

/// Look up a built-in preset by its stable id.
pub fn find(id: &str) -> Option<DatasetProfile> {
    PRESETS.iter().find(|e| e.id == id).map(|e| (e.build)())
}

fn retype(pattern: &str, kind: ChannelKind) -> RetypeRule {
    RetypeRule { pattern: pattern.into(), kind }
}

fn rename(from: &str, to: &str) -> RenameRule {
    RenameRule { from: from.into(), to: to.into() }
}

fn generic_1020() -> DatasetProfile {
    DatasetProfile {
        version:      PROFILE_VERSION,
        name:         "Generic 10-20 (monopolar)".into(),
        description:  "Standard monopolar 10-20 EEG; drops common status/trigger channels.".into(),
        reference:    ReferenceKind::Monopolar,
        cap_template: CapTemplate::Standard1020,
        mains_hz:     None,
        channels:     ChannelSetupStep {
            drop: vec!["Status".into(), "TRIG*".into(), "Event marker".into()],
            ..Default::default()
        },
    }
}

fn sleep_edf() -> DatasetProfile {
    DatasetProfile {
        version:      PROFILE_VERSION,
        name:         "Sleep-EDF (PhysioNet)".into(),
        description:  "Kemp 2000 Sleep-EDF cassette PSG (50 Hz Europe, bipolar Fpz-Cz / Pz-Oz).".into(),
        reference:    ReferenceKind::Bipolar,
        cap_template: CapTemplate::Standard1020,
        mains_hz:     Some(50.0),
        channels:     ChannelSetupStep {
            retype: vec![
                retype("EEG*",  ChannelKind::Eeg),
                retype("EOG*",  ChannelKind::Eog),
                retype("EMG*",  ChannelKind::Emg),
                retype("Resp*", ChannelKind::Resp),
                retype("Temp*", ChannelKind::Temp),
            ],
            rename: vec![
                rename("EEG Fpz-Cz",     "Fpz-Cz"),
                rename("EEG Pz-Oz",      "Pz-Oz"),
                rename("EOG horizontal", "EOG"),
                rename("EMG submental",  "EMG"),
                rename("Resp oro-nasal", "Resp"),
                rename("Temp rectal",    "Temp"),
            ],
            drop: vec!["Event marker".into()],
            ..Default::default()
        },
    }
}

fn chb_mit() -> DatasetProfile {
    DatasetProfile {
        version:      PROFILE_VERSION,
        name:         "CHB-MIT Scalp EEG (PhysioNet)".into(),
        description:  "Native 16-channel double-banana bipolar EEG (60 Hz); drops dummy channels.".into(),
        reference:    ReferenceKind::Bipolar,
        cap_template: CapTemplate::Standard1020,
        mains_hz:     Some(60.0),
        channels:     ChannelSetupStep {
            retype: vec![
                retype("ECG*", ChannelKind::Ecg),
                retype("VNS*", ChannelKind::Misc),
            ],
            drop: vec!["--".into(), ".-".into()],
            ..Default::default()
        },
    }
}

fn muse_4ch() -> DatasetProfile {
    DatasetProfile {
        version:      PROFILE_VERSION,
        name:         "Muse 4-ch headband".into(),
        description:  "Interaxon Muse (TP9, AF7, AF8, TP10 + Right AUX).".into(),
        reference:    ReferenceKind::Monopolar,
        cap_template: CapTemplate::Standard1010,
        mains_hz:     None,
        channels:     ChannelSetupStep {
            retype: vec![
                retype("TP9",       ChannelKind::Eeg),
                retype("AF7",       ChannelKind::Eeg),
                retype("AF8",       ChannelKind::Eeg),
                retype("TP10",      ChannelKind::Eeg),
                retype("Right AUX", ChannelKind::Misc),
            ],
            drop: vec!["Marker*".into()],
            ..Default::default()
        },
    }
}

fn biosemi_32() -> DatasetProfile {
    const MAP: &[(&str, &str)] = &[
        ("A1",  "Fp1"), ("A2",  "AF3"), ("A3",  "F7"),  ("A4",  "F3"),
        ("A5",  "FC1"), ("A6",  "FC5"), ("A7",  "T7"),  ("A8",  "C3"),
        ("A9",  "CP1"), ("A10", "CP5"), ("A11", "P7"),  ("A12", "P3"),
        ("A13", "Pz"),  ("A14", "PO3"), ("A15", "O1"),  ("A16", "Oz"),
        ("A17", "O2"),  ("A18", "PO4"), ("A19", "P4"),  ("A20", "P8"),
        ("A21", "CP6"), ("A22", "CP2"), ("A23", "C4"),  ("A24", "T8"),
        ("A25", "FC6"), ("A26", "FC2"), ("A27", "F4"),  ("A28", "F8"),
        ("A29", "AF4"), ("A30", "Fp2"), ("A31", "Fz"),  ("A32", "Cz"),
    ];
    DatasetProfile {
        version:      PROFILE_VERSION,
        name:         "BioSemi ActiveTwo 32-ch".into(),
        description:  "Maps BioSemi A1..A32 cap labels to 10-20 names and drops Status.".into(),
        reference:    ReferenceKind::Monopolar,
        cap_template: CapTemplate::BioSemi32,
        mains_hz:     None,
        channels:     ChannelSetupStep {
            retype: vec![retype("EXG*", ChannelKind::Misc)],
            rename: MAP.iter().map(|&(a, b)| rename(a, b)).collect(),
            drop:   vec!["Status".into()],
            ..Default::default()
        },
    }
}

fn openbci_cyton() -> DatasetProfile {
    DatasetProfile {
        version:      PROFILE_VERSION,
        name:         "OpenBCI Cyton/Daisy (template)".into(),
        description:  "Types EXG Channel* as EEG, Accel* as IMU, and drops metadata columns; rename EXG channels to your montage.".into(),
        reference:    ReferenceKind::Monopolar,
        cap_template: CapTemplate::Standard1020,
        mains_hz:     None,
        channels:     ChannelSetupStep {
            retype: vec![
                retype("EXG Channel*", ChannelKind::Eeg),
                retype("Accel*",       ChannelKind::Accel),
            ],
            drop: vec![
                "Timestamp*".into(), "Sample Index".into(),
                "Other*".into(), "Analog*".into(), "Marker*".into(),
            ],
            ..Default::default()
        },
    }
}
