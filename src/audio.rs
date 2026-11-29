//! One-shot sound playback for trigger `sound` actions.
//!
//! Each sound is fire-and-forget: the reference runtime reuses a single
//! `QMediaPlayer` and restarts it, but for short trigger sounds overlapping
//! playback feels better and costs nothing on top of `rodio`'s mixer.

use std::fs::File;
use std::io::{BufReader, Cursor};

use crate::runtime::{SoundEvent, SoundSource};

pub struct AudioEngine {
    sink: Option<rodio::MixerDeviceSink>,
    init_error: Option<String>,
    pub enabled: bool,
    pub master: f32,
    pub last_played: Option<String>,
    pub play_count: u64,
}

impl AudioEngine {
    pub fn new() -> Self {
        let (sink, init_error) = match rodio::DeviceSinkBuilder::open_default_sink() {
            Ok(sink) => (Some(sink), None),
            Err(err) => (None, Some(format!("audio output unavailable: {err}"))),
        };
        Self {
            sink,
            init_error,
            enabled: true,
            master: 0.9,
            last_played: None,
            play_count: 0,
        }
    }

    pub fn status(&self) -> Result<(), &str> {
        if let Some(err) = &self.init_error {
            return Err(err.as_str());
        }
        Ok(())
    }

    pub fn play(&mut self, event: &SoundEvent) {
        if !self.enabled {
            return;
        }
        let Some(sink) = self.sink.as_ref() else {
            return;
        };
        let volume = (event.volume * self.master).clamp(0.0, 2.0);
        let mixer = sink.mixer();

        let player = match &event.source {
            SoundSource::File(path) => match File::open(path) {
                Ok(file) => match rodio::play(mixer, BufReader::new(file)) {
                    Ok(player) => player,
                    Err(err) => {
                        self.last_played = Some(format!("error: {err}"));
                        return;
                    }
                },
                Err(err) => {
                    self.last_played = Some(format!("error: {err}"));
                    return;
                }
            },
            SoundSource::Bytes(bytes, _) => {
                let cursor = Cursor::new(bytes.as_ref().clone());
                match rodio::play(mixer, cursor) {
                    Ok(player) => player,
                    Err(err) => {
                        self.last_played = Some(format!("error: {err}"));
                        return;
                    }
                }
            }
        };

        player.set_volume(volume);
        player.detach();
        self.play_count += 1;
        self.last_played = Some(event.label.clone());
    }
}
