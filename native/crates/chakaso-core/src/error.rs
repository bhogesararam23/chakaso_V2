//! One error type for the core crate; every failure is named, none is a silent fallback.
use std::fmt;

#[derive(Debug)]
pub enum CoreError {
    Config(String),
    Shape(String),
    Checkpoint(String),
    Data(String),
    Cache(String),
    Tokenizer(chakaso_tokenizer::TokenizerError),
    Io(std::io::Error),
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(m) => write!(f, "configuration: {m}"),
            Self::Shape(m) => write!(f, "shape: {m}"),
            Self::Checkpoint(m) => write!(f, "checkpoint: {m}"),
            Self::Data(m) => write!(f, "data: {m}"),
            Self::Cache(m) => write!(f, "kv cache: {m}"),
            Self::Tokenizer(e) => write!(f, "{e}"),
            Self::Io(e) => write!(f, "I/O: {e}"),
        }
    }
}

impl std::error::Error for CoreError {}

impl From<std::io::Error> for CoreError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}
impl From<chakaso_tokenizer::TokenizerError> for CoreError {
    fn from(e: chakaso_tokenizer::TokenizerError) -> Self {
        Self::Tokenizer(e)
    }
}

pub type Result<T> = std::result::Result<T, CoreError>;
