//! The vocabularies v1 committed beside its records load here unchanged: same checksum, same fingerprint.
use chakaso_tokenizer::Vocabulary;
use std::path::PathBuf;

fn repo(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..").join(path)
}

#[test]
fn committed_vocabularies_verify_and_keep_their_fingerprints() {
    for (file, fingerprint) in [
        ("experiments/E2620/vocabulary-4a47f0281c81a9e5.json", "4a47f0281c81a9e5"),
        ("experiments/E2612/vocabulary-434debe82f949347.json", "434debe82f949347"),
    ] {
        let v = Vocabulary::load(repo(file)).expect(file);
        assert_eq!(v.fingerprint(), fingerprint, "{file}");
        assert_eq!(v.size(), 4096);
        let text = "The committee met on Tuesday; its 3 members — all of them — agreed.\n\nNext paragraph.";
        assert_eq!(v.decode(&v.encode(text)).unwrap(), text);
    }
}
