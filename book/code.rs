// Stream NUL-delimited language/source pairs so multiline examples stay intact.
#[path = "components/topcoat_prompt/highlight.rs"]
mod prompt;

use std::io::{self, Read, Write};

fn main() -> io::Result<()> {
    let mut input = String::new();
    io::stdin().read_to_string(&mut input)?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut fields = input.split_terminator('\0');
    while let Some(language) = fields.next() {
        let code = fields.next().expect("missing code");
        let markup = prompt::highlight(language, code).expect("unsupported code language");
        write!(out, "{markup}\0")?;
    }
    out.flush()
}
