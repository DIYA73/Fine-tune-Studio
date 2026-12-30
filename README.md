# Fine-tune Studio

[![tests](https://github.com/DIYA73/Fine-tune-Studio/actions/workflows/tests.yml/badge.svg)](https://github.com/DIYA73/Fine-tune-Studio/actions/workflows/tests.yml)

Upload company data, clean it, train a model, evaluate it and serve it behind an API, with a job
queue and cost tracking.

It answers questions in two ways, and they combine: fine-tune a model on your data (LoRA), or
hand a model the relevant parts of your documents when it is asked (retrieval, also called RAG).

It also learns a look: an image LoRA teaches Stable Diffusion 1.5 a fashion brand's drawing style
from a folder of images, and CLIP measures how much style it adds and how much of the asked-for
garment it keeps.

It has three training backends, chosen per job:

- char: a tiny character-level language model trained from scratch. It takes seconds, runs on the
  CPU and needs nothing downloaded, so it proves the whole pipeline.
- lora: LoRA fine-tuning of a real open model from Hugging Face (SmolLM2-135M-Instruct by default,
  Qwen2.5-0.5B-Instruct as a bigger choice). LoRA freezes the model and trains small extra matrices,
  about 1% of the parameters, so the result is a small adapter file. Ask the tuned model a question,
  or the untouched base model with "adapter": false, and compare the answers.
- dpo: preference tuning (DPO) of a LoRA job's model. From pairs of a better and a worse answer to the
  same question, the model learns to prefer the better one. Here it teaches the FAQ model to say "I
  don't know" instead of making an answer up.

## Run it

    uv run uvicorn studio.api:app --reload     then open http://127.0.0.1:8000/docs
    uv run python demo.py                      the character model: upload, train, ask
    uv run python demo_lora.py                 LoRA on a company FAQ: tuned model against base model
    uv run python demo_rag.py                  four ways to answer, scored on the same questions: original, tuned, retrieval, both
    uv run python demo_dpo.py                  DPO: the tuned model learns to say "I don't know" instead of making an answer up
    uv run python demo_image_lora.py ...       the image LoRA: learn a drawing style from a folder of images (below)
    uv run python eval_image_lora.py ...       score the image LoRA with CLIP at several strengths (below)
    uv run pytest -v                           the test suite (no downloads: a tiny model is built locally)

## Results

LoRA fine-tuning of SmolLM2-135M-Instruct on the 36-row made-up company FAQ in examples/acme_faq.jsonl,
run on a laptop CPU with demo_lora.py:

- 4,884,480 of 139,399,488 parameters trained (3.5%), 20 epochs in 33 seconds
- training loss 2.51 down to 0.001; loss on rows it never trained on 0.29 (perplexity 1.34)
- the original model invented its answers ("The refund window for Acme Cloud is 10 days"); the tuned
  model answered 4 of 5 questions correctly, including a new wording of a question it had seen
- the one miss: "Can I get my money back?" got the student-discount answer, a confident wrong fact.
  That is what the evaluate endpoint is for: it scores both models on questions worded differently
  from the training data, and tells you when a question was also in the training data

### Four ways to answer, scored on the same 18 reworded questions

demo_rag.py trains the LoRA model and then answers 18 questions that are worded differently from the
training data (examples/acme_eval.jsonl), in four ways. An answer counts as right when its f1 against
the true answer is at least 0.8.

    original model            0 of 18
    tuned with LoRA          11 of 18
    original + retrieval      1 of 18
    tuned + retrieval         9 of 18

Retrieval itself worked: the chunk with the right answer was ranked first for 15 of 18 questions and
within the top 3 for 17 of 18.

- Fine-tuning taught the model the company's facts: 0 of 18 became 11 of 18, on questions it never
  trained on.
- Search was not the problem, the model was. Even with the right chunk in its prompt, the original
  135M-parameter model answered only 1 of 18 correctly: a model this small cannot reliably use text it
  is shown.
- Adding retrieval to the tuned model made it worse (11 down to 9). It was tuned on bare questions and
  never saw a prompt with context in it, so the extra text probably confused it. Tuning on prompts that
  include retrieved chunks, or using a larger model, is the next experiment.

### Saying "I don't know": preference tuning with DPO

The tuned model knows the FAQ's facts, but it answers every question as if the FAQ covered it: asked
"Can I pay with PayPal?", it said "Yes, you can buy Python with PayPal." DPO (Direct Preference
Optimization, Rafailov et al., 2023) teaches it with pairs of answers to the same question, one chosen
and one rejected, so each pair says what to avoid as well as what to write. It makes the chosen answer
more likely than the rejected one, each measured against a frozen copy of the model it started from,
so the model moves only where the pairs push it.

examples/acme_preferences.jsonl has 102 pairs. For 30 questions the FAQ doesn't answer, the handoff
"I don't have that information. Please contact Acme support." beats a confident made-up answer. For
the FAQ's own questions, the right answer beats a near miss (a wrong number, or another question's
answer), and it also beats the handoff, so the model doesn't learn to hand everything off.

demo_dpo.py trains the LoRA model, then 8 epochs of DPO from it (40 seconds on a laptop CPU), and
scores both models on the 18 reworded FAQ questions and on 14 new questions the FAQ doesn't answer
(examples/acme_unknown_eval.jsonl, where the right answer is the handoff):

                                       LoRA model   DPO (alpha 1)   plain DPO (alpha 0)
    FAQ questions answered right        11 of 18       9 of 18          1 of 18
    new questions handed off             0 of 14      10 of 14          0 of 14

- 10 of the 14 new questions now get the handoff, and the FAQ score drops from 11 to 9 of 18. On the
  10 pairs held out for validation, the chosen answer was the more likely one for 8 before and all 10
  after.
- The 4 new questions it still answers sit next to FAQ facts: last year's revenue (it answered with a
  price), a teachers' discount (it gave the student discount), extra storage by the gigabyte, and a
  Premium plan (it gave the Team plan's price). The pairs taught it that questions unlike the FAQ get
  the handoff; questions close to an FAQ answer need pairs of their own.
- Four FAQ answers changed. The Team price became complete ("for up to 10 seats"), and three got
  worse: support hours lost "Monday to Friday", the data location lost "Virginia or Singapore", and
  the API limit became "60 minutes per request per key". The same run on a Linux machine with PyTorch
  2.16 kept 11 of 18 and lost only the support hours: with this little data, small differences in
  floating-point arithmetic between machines move an answer or two.
- Plain DPO broke the model. Its loss only asks for a gap between the chosen and the rejected answer,
  and the model can widen that gap by making both less likely. Here it did: on the held-out pairs, the
  chosen answers' log-probability per token fell from -1.50 to -3.15 while the rejected ones' fell from
  -5.61 to -9.60. The training loss reached 0.001, the held-out pairs stayed at 8 of 10, and the answers
  filled up with invented numbers ("New accounts get a 125 day free trial") and broken words. alpha adds
  the chosen answers' own next-token loss (as in Pang et al., 2024 and Llama 3): with alpha 1 the chosen
  answers rose from -1.50 to -0.28 per token, and the rejected ones fell to -5.86. alpha=0 turns it
  off; every DPO job reports these four numbers.

## The pipeline

    GET  /health                   {"status": "ok"} while the API is running
    POST /datasets                 upload a JSON Lines file of {"prompt": ..., "response": ...} rows, or
                                   of {"prompt": ..., "chosen": ..., "rejected": ...} preference pairs for DPO.
                                   Invalid rows and duplicates are dropped and you get a report back.
    GET  /datasets                 every dataset in ID order, with the same fields as GET /datasets/{id}
    GET  /datasets/{id}            the stored details of one dataset
    GET  /datasets/{id}/preview    the first rows of the cleaned dataset
    POST /jobs                     queue a training job: name, dataset_id, lr, epochs and, for LoRA,
                                   backend "lora", base_model and rank; for DPO, backend "dpo", from_job
                                   (a finished LoRA job to start from), rank, beta and alpha
    GET  /jobs                     every job, with the same fields as GET /jobs/{id}
    GET  /jobs/{id}                status (queued, running, done, failed), the loss after every epoch,
                                   validation loss and perplexity, measured seconds, estimated and actual cost;
                                   for DPO, how often the chosen answer is the more likely one, and the chosen
                                   and rejected answers' log-probability per token, before and after
    POST /jobs/{id}/generate       ask the trained model a question (prompt, temperature, seed); for LoRA
                                   and DPO jobs "adapter": false asks the model the job started from instead
                                   (for LoRA the base model, for DPO the LoRA model)
    POST /jobs/{id}/evaluate       LoRA and DPO jobs: score the model the job started from and the tuned model
                                   on an uploaded dataset of questions the model never trained on (exact match,
                                   contains, f1)

## Retrieval (RAG)

Upload a document and ask questions that are answered from it, with no training:

    POST /knowledge                upload a text or markdown file (up to 1 MB). It is cut into chunks, an
                                   embedding model turns each chunk into a vector, and the index is saved
    POST /knowledge/{id}/ask       a question: the most similar chunks (cosine similarity) are put into the
                                   prompt and the model answers from them; the answer comes with its sources.
                                   Give a LoRA "job_id" to answer with the tuned model
    POST /knowledge/{id}/evaluate  score retrieval (is the right chunk found?) and the answers (is the model
                                   right?) separately, on a dataset of questions and their right answers

Embedding models: minilm (English, 90 MB) or multilingual-e5-small (many languages, 470 MB).

## Image LoRA: a fashion brand's drawing style

The same idea for images: a LoRA on Stable Diffusion 1.5's UNet learns a look from a folder of
pictures. A brand's own designs would go in; here 17 public-domain fashion plates, hand-coloured
prints from 19th-century fashion magazines, stand in for them. Training runs on the GPU of a 16 GB
Apple Silicon Mac: 800 steps in 16 minutes, 1,594,368 of 861,115,332 UNet parameters (0.19%), a
6.4 MB file.

![The 17 training plates](docs/image-lora/training_plates.jpg)

    uv run python fetch_fashion_plates.py          the plates, from The Met's Open Access collection
    uv run python demo_image_lora.py data/plates --out data/image-lora/plates-captioned
                                                   train, then draw the same prompts with and without the LoRA
    uv run python demo_image_lora.py --adapter data/image-lora/plates-captioned --scale 1 1.5 2
                                                   draw again at several strengths, side by side
    uv run python eval_image_lora.py data/image-lora/plates-captioned --images data/plates
                                                   score every strength with CLIP

Every image has a caption: a .txt file next to it that says what it shows ("two women in bustle
dresses and tall hats, one in a blue and white checked dress with a fan, ..."). The trigger phrase,
"neergz style", goes in front of every caption, and in front of every prompt that should get the look.

![The base model, then the LoRA at strength 1, 1.5 and 2](docs/image-lora/strengths.jpg)

### What it showed

**Captions decide what the trigger learns.** The first run gave every plate the same caption, "a
fashion design". The trigger then learned what the plates show as well as how they are drawn: asked
for a denim jacket or a floral summer dress, the LoRA drew 1860s gowns. Whatever the captions leave
out, the trigger learns. Captions that say who and what is in each plate leave it only the style, and
the garments in the prompt survive, as in the picture above.

![One caption for every plate, at strength 1.6: whatever the prompt asks for, 1860s gowns](docs/image-lora/without_captions.jpg)

**The strength is a trade-off, so it is measured.** eval_image_lora.py draws 8 garments with the base
model and at 5 strengths, and scores the drawings with CLIP (ViT-B/32) on the two measures
style-tuning papers report. Style is how much a drawing looks like the training plates: its image
similarity to all 17, averaged. Garment is how well it still matches the prompt with the trigger left
out: image-text similarity.

| strength | style (CLIP-I) | garment (CLIP-T) |
|---|---|---|
| base model | 0.446 | 0.298 |
| 1 | 0.492 | 0.307 |
| 1.25 | 0.520 | 0.308 |
| 1.5 | 0.555 | 0.301 |
| 1.75 | **0.571** | 0.293 |
| 2 | 0.552 | 0.283 |
| the training plates, among themselves | 0.811 | |

Style rises until 1.75 while the garment score stays within 2% of the base model's (0.293 against
0.298). At 2 both fall: the drawings start to come apart. The script picks the most style that keeps
the garment score within 5% of the base model's, which is 1.75. The cost is uneven, though: from 1.5
to 1.75 the trench coat drops from 0.312 to 0.279, and the pleated skirt with a silk blouse from 0.288
to 0.254, so 1.5 is the safer choice when the garment matters more than the look.

**The style reaches what the plates show.** Gowns, dresses, coats and suits become plates. A denim
outfit and a knitted sweater stay photographs up to 1.75, and at 2 the denim turns into a cartoon:
17 plates of 19th-century fashion show nothing like them. A brand that trains on its own designs
covers its own garments.

17 training images, and 8 prompts with one seed each, make these scores an indication rather than a
benchmark; --seeds 0 1 2 gives steadier ones. Stable Diffusion 1.5 (CreativeML OpenRAIL-M licence)
draws at 512 x 512, and its safety checker, which stays on, now and then blacks out an evening gown
by mistake: draw again with another --seed.

The plates are public domain (CC0), from The Metropolitan Museum of Art's Open Access collection:
[386320](https://www.metmuseum.org/art/collection/search/386320), [398875](https://www.metmuseum.org/art/collection/search/398875), [398882](https://www.metmuseum.org/art/collection/search/398882), [398884](https://www.metmuseum.org/art/collection/search/398884), [399205](https://www.metmuseum.org/art/collection/search/399205), [399206](https://www.metmuseum.org/art/collection/search/399206), [399208](https://www.metmuseum.org/art/collection/search/399208), [399211](https://www.metmuseum.org/art/collection/search/399211), [399212](https://www.metmuseum.org/art/collection/search/399212), [399214](https://www.metmuseum.org/art/collection/search/399214), [399219](https://www.metmuseum.org/art/collection/search/399219), [399220](https://www.metmuseum.org/art/collection/search/399220), [399310](https://www.metmuseum.org/art/collection/search/399310), [399311](https://www.metmuseum.org/art/collection/search/399311), [399313](https://www.metmuseum.org/art/collection/search/399313), [421678](https://www.metmuseum.org/art/collection/search/421678), [919442](https://www.metmuseum.org/art/collection/search/919442).

## Settings that matter

    lr              character model: about 0.01. LoRA and DPO: about 0.0002 to 0.0005 (the API refuses more than 0.01)
    epochs          one epoch is one pass over the dataset; LoRA on a small dataset needs 10 to 30, DPO on
                    the 102 pairs 8
    rank            LoRA and DPO: the size of the adapter (4, 8, 16 or 32); bigger learns more and costs more
    beta            DPO only: how closely the model is held to the one it started from (default 0.1; bigger
                    stays closer)
    alpha           DPO only: the weight of the chosen answers' own loss (default 1; 0 is plain DPO)
    STUDIO_DEVICE   the CPU by default, a CUDA GPU when there is one; STUDIO_DEVICE=mps tries the Mac GPU

## How it fits together

    studio/dataset_tools.py   parse, validate, clean and write JSON Lines
    studio/trainer.py         the character model: training, evaluation, saving and generation
    studio/lora.py            the LoRA backend: tokens and labels, training, adapter saving, generation
    studio/dpo.py             the DPO backend: preference pairs, the loss against a frozen reference, training from a LoRA job
    studio/retrieval.py       chunking, embedding, cosine-similarity search, saving the index
    studio/rag.py             the prompt with the retrieved chunks, and scoring retrieval and answers apart
    studio/knowledge.py       the /knowledge endpoints
    studio/image_lora.py      the image LoRA: captions, Stable Diffusion 1.5 LoRA training, saving, drawing at several strengths
    studio/image_eval.py      CLIP scores for the image LoRA: style (like the training images) and garment (like the prompt)
    studio/evaluation.py      exact match, contains and f1
    studio/jobs.py            the queue: one worker thread trains one job at a time
    studio/costs.py           cost tracking: each backend's estimate is fitted from its own finished jobs
    studio/api.py             the HTTP endpoints; studio/schemas.py is their contract

## Known limits

- Jobs are kept in memory: restart the server and the job list is empty (trained models stay on disk).
- The text trainers run on the CPU. The character model takes up to 200,000 characters of data, LoRA
  up to 1,000 rows and DPO up to 500 pairs, of at most 256 tokens each. Bigger datasets need a GPU
  backend.
- A DPO job starts from a LoRA job in the job list, so after a restart the LoRA job has to be trained
  again first.
- The image LoRA wants a GPU (CUDA, or an Apple Silicon Mac's): on a CPU it takes hours. It runs from
  the command line and is not yet a job in the API's queue.
- LoRA downloads its base model the first time it is used (about 270 MB for SmolLM2-135M-Instruct).
- LoRA uses a plain "Q: ... A: ..." format instead of the model's chat template, so it works with any
  causal language model.
- A model trained on a few dozen examples learns those facts, not general skills. New wordings of a
  question need more, and more varied, data.
- The queue is one worker thread, not a GPU cluster, and the cost uses a pretend GPU price.

## Next

A GPU run with a larger model, preference pairs for the questions next to the FAQ's facts, the image
LoRA as a job in the API (upload images, caption them
automatically, train, score), a database for the jobs and the knowledge bases, several documents in one
knowledge base, a web dashboard.
