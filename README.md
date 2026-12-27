# Latent Atlas

<!-- product-intro-video -->
<a href="https://github.com/awdemos/latent-atlas/releases/download/intro-video/awdemos-latent-atlas-intro.mp4?v=3"><img src="https://github.com/awdemos/latent-atlas/releases/download/intro-video/awdemos-latent-atlas-preview.gif?v=3" alt="Latent Atlas intro video preview (click for full video with sound)" width="100%"></a>

<p align="center"><a href="https://github.com/awdemos/latent-atlas/releases/download/intro-video/awdemos-latent-atlas-intro.mp4?v=3">Watch or download the intro video with sound (MP4)</a> | <a href="https://github.com/awdemos/latent-atlas/releases/download/intro-video/awdemos-latent-atlas-poster.jpg?v=3">Poster image</a></p>
<!-- /product-intro-video -->


Latent Atlas is a Rust command line tool that asks a language model yes/no questions about entities across many years, then scores and plots the answers. The output is a probability field over entity by year, which shows where the model thinks an interval starts and ends, and how far those edges are from the truth.

The starting point is the "land or water?" experiment described by Andrej Karpathy ([post](https://x.com/karpathy/status/2105909609487872075)): ask a model "Land." or "Water." at thousands of coordinates, plot the token probabilities, and coastlines appear even though the model was never shown a map. Latent Atlas applies the same idea to time instead of geography.

| land/water probe | Latent Atlas |
|---|---|
| sweep latitude and longitude | sweep the year axis |
| prompt "Land." or "Water." | prompt "Yes" or "No" |
| probability of land at a coordinate | probability the entity is active in a year |
| coastline error in pixels | boundary error in years |
| the globe | a timeline |

Probing something like "was Julius Caesar alive?" across many entity and year pairs gives you the model's implicit timeline: where eras begin and end, how far the interval edges drift, and where the model is confidently wrong. The method works for any factual claim over a controlled dimension (geography, technology availability, software versions, policy boundaries); the bundled fixtures are mostly historical because birth and death dates, reigns, wars and publication dates are cleanly labelled.

The result is not a single accuracy score. It is a map: which periods the model handles confidently, where its interval edges drift, and how its stated confidence compares with reality.

## What it does

- **Probes any OpenAI-compatible endpoint** (vLLM, Ollama, OpenAI, Together, Fireworks and similar) that returns logprobs, the per-token probability distribution. Each query asks for one token, so a sweep is a few thousand short requests.
- **Renders the probability field** as a PNG heatmap (entity by year), per-entity probability curves as SVG, a boundary-error histogram and a calibration plot.
- **Computes metrics**: accuracy, AUROC (area under the receiver operating characteristic curve, i.e. how well the model separates true from false intervals), log loss, Brier score (mean squared error of the probabilities), boundary error in years, interval IoU (intersection over union between the model's confident interval and the true one), and temporal smoothness. Results are stratified by date band (interior, near-boundary, far, era-confusable) and by relation (alive, ongoing, exists, available).
- **Builds benchmarks from Wikidata** (people, events, polities, works, technologies) with resumable fetches, or takes hand-curated CSV fixtures.
- **Runs offline** against a deterministic mock model, which is what the tests and the demo use.

### Example runs

A 15-entity fixture against local Ollama models, 96 queries:

| model | accuracy | AUROC | Brier | interval IoU |
|---|---|---|---|---|
| nimble (9B, Bespoke Labs) | 0.817 | 0.916 | 0.126 | 0.596 |
| ternary-bonsai (1.7B) | 0.729 | 0.763 | 0.210 | 0.476 |

In that run nimble handled far dates well but its interval edges were close to chance: boundary error of about 181 years on start dates against 77 years on end dates.

A larger run over the bundled fixtures, 2,752 queries (244 Correlates of War sovereign states for the `exists` relation, PyPI top-100 packages for `available`), is written up in [`reports/nimble-cow-pypi-eval1/`](reports/nimble-cow-pypi-eval1/) with methodology, per-band tables and the plots. That directory is intended as a template for your own evaluation write-ups.

| model | accuracy | AUROC | Brier |
|---|---|---|---|
| nimble (9B) | 0.729 | 0.873 | 0.180 |
| ternary-bonsai (1.7B) | 0.662 | 0.745 | 0.210 |

The report's finding for that run: nimble was accurate on years where a state clearly existed, but kept answering "yes, it exists" for states dissolved between 1861 and 1945 (Tuscany, Bavaria, Austria-Hungary, historical Germany), so accuracy after dissolution was around 20 percent. The 1.7B model failed in the opposite direction, answering "No" most of the time, which makes it right about dissolutions by default rather than by knowledge. PyPI packages behaved sensibly for both models, which suggests the effect is specific to how polities are represented rather than a general yes/no bias.

## Bundled fixtures

Copy any of these into `atlas-data/raw/` (or pass `--data`) and the pipeline runs on them. Each one is reproducible from its source with the matching `scripts/*2fixture.py` converter, which needs Python 3. Attribution requirements are carried in each row's `notes` column. You can check the row counts yourself with `wc -l fixtures/*.csv`.

| fixture | rows | relation | source |
|---|---|---|---|
| `curated_roman.csv` | 15 | mixed | hand-curated showcase |
| `curated_romans_dprr.csv` | 2,480 | alive | De Prosopographia Romana Reipublicae (DPRR) prosopography |
| `curated_persons_snapdrgn.csv` | 2,000 | alive | SNAP-DRGN ancient persons dataset |
| `curated_polities_cow.csv` | 244 | exists | Correlates of War (COW) state system |
| `curated_conflicts_ucdp.csv` | 614 | ongoing | UCDP (Uppsala Conflict Data Program) conflict termination |
| `curated_works_openlibrary.csv` | 900 | available | Open Library (CC0) |
| `curated_documents_regesta.csv` | 1,500 | available | Regesta Imperii (CC BY 4.0) |
| `curated_inscriptions_edh.csv` | 1,500 | available | Epigraphic Database Heidelberg (EDH) |
| `curated_tech_adoption_cominhobijn.csv` | 3,000 | available | Comin-Hobijn CHAT technology adoption panel |
| `curated_software_endoflife.csv` | 1,000 | active | endoflife.date (CC BY-SA 4.0) |
| `curated_software_pypi.csv` | 100 | available | PyPI top-100 by downloads |

Together they cover roughly 300 BCE to the present: ancient persons and inscriptions, medieval charters, modern states and wars, literature, and two software or technology eras for anachronism probes.

## Install

Prerequisites:

- Rust 1.88 or newer (the crate declares edition 2024).
- For real probing, an OpenAI-compatible model endpoint that returns `logprobs` and `top_logprobs`. Local endpoints such as Ollama or vLLM work. The mock mode needs nothing.
- Python 3 only if you want to regenerate fixtures with the converters in `scripts/`.

```bash
git clone https://github.com/awdemos/latent-atlas.git
cd latent-atlas
cargo install --path .

# or run without installing
cargo run --release -- --help
```

The binary is called `atlas`. Everything it writes goes under `./atlas-data/`, which is gitignored.

## Quickstart

**Offline demo, no network and no API key.** This runs the whole pipeline on a bundled fixture against a deterministic mock model:

```bash
atlas demo --mock
```

Outputs land in `atlas-data/runs/mock-atlas-v1/score_maps/`: `heatmap.png`, one `curve_<name>_<relation>_<id>.svg` per entity, `boundary_error.svg`, `calibration.svg`, and `metrics.json`. It also writes the generated query files under `atlas-data/generated/`, which the next step reuses.

**A real local model via Ollama.** Run `atlas demo --mock` first (or `atlas generate`) so that a query file exists, then check what you have:

```bash
ls atlas-data/generated/

ollama pull llama3.1:8b
export ATLAS_BASE_URL="http://localhost:11434/v1"
export ATLAS_API_KEY="ollama"      # any non-empty string works for Ollama
export ATLAS_MODEL="llama3.1:8b"

atlas probe --input atlas-data/generated/alive_yesno_sweep.ndjson
atlas score  --run "atlas-data/runs/llama3.1:8b"
atlas render --run "atlas-data/runs/llama3.1:8b"
```

**A cloud API:**

```bash
export ATLAS_BASE_URL="https://api.openai.com/v1"
export ATLAS_API_KEY="sk-..."
export ATLAS_MODEL="gpt-4o-mini"
atlas probe --input atlas-data/generated/alive_yesno_sweep.ndjson --concurrency 32
```

## CLI reference

Global flag: `--data <dir>` (default `atlas-data`), the dataset root.

| command | what it does |
|---|---|
| `demo [--mock]` | End-to-end run on the bundled fixture: canonical parquet, queries, probe, metrics, score maps. |
| `fetch --entity-type <person\|event\|polity\|organization\|work\|technology> --limit <n>` | Fetch facts from Wikidata with SPARQL (the Wikidata query language) into `raw/`. Resumable. |
| `normalize` | Parse `raw/` (Wikidata NDJSON, newline-delimited JSON, plus curated CSVs) into `canonical/*.parquet` (columnar analytics files): entities, intervals, provenance. |
| `generate [--relation <r>] [--mode eval\|sweep]` | Build Yes/No query files in `generated/`. `eval` is a stratified 8-per-entity benchmark; `sweep` is a dense year grid for maps. |
| `split` | Write entity-disjoint train/dev/test split tables into `splits/`. |
| `probe --input <file> [--model <name>] [--mock] [--concurrency 16]` | Score every query against a model and append `*.responses.ndjson` into `runs/<model>/`. Concurrent and resumable. |
| `score --run <dir>` | Compute `metrics.json` for a run directory. |
| `render --run <dir> [--curves 25]` | Render score maps into `<run>/score_maps/`. |

### Configuration (environment variables)

| variable | required | meaning |
|---|---|---|
| `ATLAS_MODEL` | yes, unless you pass `--model` | Model name sent to the endpoint. |
| `ATLAS_BASE_URL` | no | OpenAI-compatible base URL. Default `https://api.openai.com/v1`. |
| `ATLAS_API_KEY` | no | Bearer token. May be empty for keyless local endpoints such as Ollama or vLLM. |
| `ATLAS_ASSISTANT_PREFILL` | see FAQ | Text pre-filled as the assistant turn, for example `Answer:`. Needed by reasoning models. |

## FAQ

**My model errors with "Yes/No absent from top_logprobs".**
Some models open with a reasoning or "thinking" token instead of an answer, which pushes Yes/No out of the top-20 logprobs. Pre-fill the assistant turn so the first generated token is the answer:

```bash
export ATLAS_ASSISTANT_PREFILL="Answer:"
```

This was observed to work with Ollama's nimble at the time of writing. Note that the prefill conditions the probe on "answer mode", which changes the measured distribution slightly, so mention it when you publish results.

**Which Ollama version do I need?** Recent versions of the library models worked at the time of writing, and Ollama's OpenAI-compatible shim passes through the `logprobs` and `top_logprobs` fields the tool needs. Check your own version if a model misbehaves.

**How much does a run cost?** One completion token per query plus the prompt. The bundled fixture's full sweep is on the order of 7,500 queries; in one local run that finished quickly, and cost on a cloud API depends on your provider's pricing. Wikidata-scale benchmarks scale linearly with entity count.

**My run got interrupted.** Everything is resumable. `probe` deduplicates by query ID and skips finished rows, and `fetch` resumes at the last complete page. Partial lines left by a kill are repaired on resume.

**How do I add my own entities?** Drop a CSV into `atlas-data/raw/` using the schema in `fixtures/curated_roman.csv`: entity id, type, name, relation, start and end year, confidence. Then run `atlas normalize`, `atlas generate --mode sweep`, and `atlas probe`. Years are astronomical (`1 BCE = 0`, `100 BCE = -99`); open-ended intervals leave the end year empty.

**What do the metrics mean?**

- *Boundary error*: the year where the model's P(Yes) crosses 0.5, compared with the true interval edge, in years.
- *Interval IoU*: overlap between the model's confident interval and the true one.
- *Smoothness*: average year-to-year probability jump. A noisy map means an unstable representation, not just uncertainty.
- Bands: `interior` and `far_*` probe broad knowledge, `near_before` and `near_after` probe boundary precision, and `era_confusable` dates are years when a different famous entity of the same type was active, which tests entity discrimination rather than chronology.

**How large a benchmark should I build?** The 15-entity fixture only demonstrates the method. Meaningful comparisons need a few hundred entities, and `fetch` scales to tens of thousands. Date precision is carried honestly: `year`, `decade`, `century` and `approximate` markers flow through to the labels instead of being rounded into exact years.

**Is this interpretability?** No. It is a systematic probe of model outputs along controlled input dimensions. It does not read activations, and a sharp coastline does not mean the model stores a map; it means the behaviour is spatially coherent. The maps are evidence about behaviour, not pictures of internal representations.

## Development

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

All three should pass before you commit. Tests live in `tests/` (including an end-to-end pipeline test) alongside unit tests in `src/`, and none of them need network access, a database or an API key.

Conventions in this repo:

- `atlas-data/` is generated state and is gitignored. Do not commit it.
- Years are astronomical integers internally (`1 BCE = 0`). Display strings such as `100 BCE` come from `year::display_year` and are produced only at prompt and output time.
- Public items carry doc comments. I/O errors use `anyhow::Context` and name the path. No panics on user-supplied data.
- Generation is deterministic: seeded RNG and pinned split hashes. Do not introduce unseeded randomness.

For the library side, start at `src/lib.rs` for the module layout and `src/model.rs` for the `ModelClient` trait, which is the single place you implement to plug in a new backend. `model::MockClient` shows the contract and is what the test suite uses.

## License

MIT, see [LICENSE](LICENSE). Derived data comes from Wikidata (CC0) plus hand-curated additions; see the `notes` column of each fixture for its source terms.
