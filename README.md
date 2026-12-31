# Fine-Tune With Less

<!-- series -->
*Project 18 of 20 in my NLP from scratch series. Previous: [BERT in Miniature](https://github.com/bhargav0823aus-rgb/bert-in-miniature) · next: [Choosing the Next Word](https://github.com/bhargav0823aus-rgb/choosing-the-next-word)*
<!-- /series -->

BERT has 110 million numbers. To teach it something new, the usual way is to adjust **all** of them. That takes time and memory, and you end up with a full copy of the model for every task.

**LoRA** (low-rank adaptation) leaves the big model alone and learns a small correction beside it. This project builds LoRA from scratch and asks: how little can you train and still get a good result?

![A big frozen table and two thin ones](images/lora.png)

## The idea

A layer in BERT multiplies by a table *W* with 768 × 768 numbers. LoRA freezes *W* and adds two thin tables beside it, *A* and *B*. Multiplied together, they are as large as *W* again:

`output = x·W + x·A·B × scale`

**Why should so few numbers be enough?** The bet is that learning a task does not need a complicated change. Think of a sound mixer with 768 sliders: to make a song a little warmer, you do not move them all in unrelated ways. A few movements, each shifting many sliders together, will do. The number of such movements is called the **rank**.

## An example by hand

Take a table that does nothing: *W* = [[1, 0], [0, 1]]. The input (1, 5) comes out as (1, 5).

Now add a correction of rank 1, with *A* = [[1], [0]], *B* = [[0, 3]] and a scale of 2. The input times *A* is 1 × 1 + 5 × 0 = **1**. That times *B* is (0, 3), and with the scale (0, 6). The output is (1, 5) + (0, 6) = **(1, 11)**.

The big table never changed. *A* decides what to look for in the input (here, the first number), and *B* decides what to do about it (raise the second one). A [test](tests/test_smalltune.py) checks exactly this example.

## How the code works

LoRA itself is about 50 lines, in [lora.py](src/smalltune/lora.py).

**1. Freeze the layer, and add A and B.** *B* starts at zero, so at first the model behaves exactly as before:

```python
self.A = nn.Parameter(torch.empty(n_in, r).normal_(0, 1 / math.sqrt(r)))
self.B = nn.Parameter(torch.zeros(r, n_out))
```

**2. Add the correction to the output:**

```python
def forward(self, x):
    out = self.layer(x)
    return out if self.merged else out + self.drop(x) @ self.A @ self.B * self.scale
```

**3. When training is done, merge.** Add *A·B* into *W* once. The model is then exactly as fast as the original, with nothing extra to run. You can also take the correction out again and put in another one, like changing a lens.

**Where does it go?** I use it on the *query* and *value* tables of all 12 blocks. On top sits one new layer that decides between "positive" and "negative". In this picture, the green parts learn and the grey parts stay frozen:

![Where LoRA goes](images/where-it-goes.png)

## What I found

I trained BERT to judge film reviews in nine ways, each time with the same 64,099 labelled snippets.

![Results](results/scores.png)

| What learns | Numbers trained | Share of the model | New sentences | Held-back snippets | File to save |
|---|---|---|---|---|---|
| Only the new layer | 1,538 | 0.001% | 85.4% | 85.4% | 10 kB |
| The bias numbers too | 104,450 | 0.10% | 90.6% | 89.1% | 0.4 MB |
| LoRA, rank 1 | 38,402 | 0.04% | 90.4% | 88.7% | 0.2 MB |
| LoRA, rank 2 | 75,266 | 0.07% | 90.5% | 88.8% | 0.3 MB |
| LoRA, rank 4 | 148,994 | 0.14% | 91.5% | 89.3% | 0.6 MB |
| LoRA, rank 8 | 296,450 | 0.27% | 90.5% | 89.2% | 1.2 MB |
| LoRA, rank 16 | 591,362 | 0.54% | 90.8% | 90.1% | 2.4 MB |
| LoRA, rank 32 | 1,181,186 | 1.08% | 91.6% | 89.7% | 4.7 MB |
| **Everything** (normal fine-tuning) | 109,483,778 | 100% | 92.8% | 91.7% | 438 MB |

*New sentences: 872 of them. With so few, each number could be off by about 2 points, as the bars in the chart show. Held-back snippets: 3,250 pieces of training sentences that were kept aside.*

**A tiny correction gets most of the gain.** The new layer alone reaches 85.4%. Training everything adds 7.4 points. LoRA with rank 1 trains 0.04% of the numbers and gets 5 of those 7.4 points.

**Training everything is still the best.** It leads by 1 to 2 points on new sentences, and by 2 to 3 on the held-back snippets.

**A higher rank helps only a little.** From rank 1 to rank 32, both scores rise by about 1 point. The order of neighbouring ranks is mostly luck.

**You save space, not time.** A correction of rank 8 takes 1.2 MB, against 438 MB for the whole model, so 365 different skills fit in the space of one copy. Training needs 2.4 GB of graphics memory in place of 4.1 GB. But it takes almost as long (3 minutes against 4), because every review still has to pass through all of BERT.

**There is an even simpler way.** Most layers of BERT have a few numbers that are only added at the end, the *bias* numbers. Training just those gets 90.6%, as good as LoRA with a small rank.

### So was the bet right?

Half right. After training everything, I looked at how each query and value table had changed (the chart on the right). If the change were simple, a few directions would hold nearly all of it. They do not: the strongest one holds 14%, eight hold 36%, and even 64 hold only 70%. Full training changes BERT in a great many small ways at once. (These are shares of the squared change, averaged over the 24 tables.)

But most of that is not needed. A single direction per table, chosen well, already gets most of the gain.

### The most useful mistake

The LoRA paper writes the scale as *alpha ÷ rank* and keeps alpha the same. My first version did that too, with alpha = 16. For rank 8 the scale is then 2, but for rank 1 it is 16, so every step is eight times as large. Training fell apart, and the model called every review positive: **50.9%**. With a scale of 2 for every rank, rank 1 gets **90.4%**.

## Code map

![Every file and function](docs/code-map.png)

**[Read the full guide](docs/CODE_MAP.md)** to see why each of these 23 functions, classes and methods is there, and what uses it. Every name in the guide links to its code.

## Run it

```bash
pip install -e .[dev]
python -m pytest                  # downloads nothing. It uses a tiny BERT with random numbers
python download.py                # 3 MB
python -m smalltune.evaluate      # about 30 minutes on a laptop GPU. The first run also downloads BERT (440 MB)
python -m smalltune.plots
```

To use it on your own model:

```python
from smalltune.lora import add_lora, save_small

layers = add_lora(model, names=("query", "value"), r=8)   # freezes the model and wraps 24 layers
...                                                       # train as usual
save_small(model, "my_task.pt")                           # saves only what was learned
for layer in layers:
    layer.merge()
```

## Limits

- **Only LoRA is from scratch.** BERT itself comes from Hugging Face. I build a small one by hand in [BERT in Miniature](https://github.com/bhargav0823aus-rgb/bert-in-miniature).
- **One run for each method.** The learning rates are common choices that I did not tune, so each method might do a little better.
- **One easy task.** Judging film reviews is a common test. A task further away from what BERT knows may need a higher rank.
- **BERT is small by today's standards.** LoRA matters most for models with billions of numbers, where training everything does not fit on one graphics card.

## Credits

- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2021)
- Aghajanyan, Zettlemoyer and Gupta, *Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning* (2020), for the idea that few directions are enough
- Ben Zaken, Ravfogel and Goldberg, *BitFit* (2021), for training only the bias numbers
- Devlin et al., *BERT* (2018), using Hugging Face's `bert-base-uncased`, and SST-2, Socher et al. (2013)

<!-- series -->
## The whole series

<details>
<summary>All 20 projects</summary>

**Text basics**

1. [Cleaning Messy Text](https://github.com/bhargav0823aus-rgb/cleaning-messy-text): tokeniser, sentence splitter, stemmer
2. [Three Ways to Split Words](https://github.com/bhargav0823aus-rgb/three-ways-to-split-words): BPE, WordPiece, Unigram
3. [Build a Search Engine](https://github.com/bhargav0823aus-rgb/build-a-search-engine): inverted index, TF-IDF, BM25
4. [Fix My Spelling](https://github.com/bhargav0823aus-rgb/fix-my-spelling): edit distance, noisy channel
5. [Predict the Next Word](https://github.com/bhargav0823aus-rgb/predict-the-next-word): n-grams, Kneser-Ney

**Classic machine learning**

6. [Is This Spam?](https://github.com/bhargav0823aus-rgb/is-this-spam): Naive Bayes
7. [Good Review, Bad Review](https://github.com/bhargav0823aus-rgb/good-review-bad-review): logistic regression
8. [Name That Word Type](https://github.com/bhargav0823aus-rgb/name-that-word-type): hidden Markov model, Viterbi
9. [Find the Names](https://github.com/bhargav0823aus-rgb/find-the-names): conditional random field
10. [How Sentences Fit Together](https://github.com/bhargav0823aus-rgb/how-sentences-fit-together): dependency parser
11. [What Is This About?](https://github.com/bhargav0823aus-rgb/what-is-this-about): LDA topic model
12. [The Short Version](https://github.com/bhargav0823aus-rgb/the-short-version): TextRank, ROUGE

**Neural networks**

13. [Tiny Autograd](https://github.com/bhargav0823aus-rgb/tiny-autograd): automatic differentiation
14. [Networks With Memory](https://github.com/bhargav0823aus-rgb/networks-with-memory): RNN, GRU, LSTM
15. [Reading With Filters](https://github.com/bhargav0823aus-rgb/reading-with-filters): convolutional network
16. [Translate With Attention](https://github.com/bhargav0823aus-rgb/translate-with-attention): seq2seq with attention, BLEU

**Modern language models**

17. [BERT in Miniature](https://github.com/bhargav0823aus-rgb/bert-in-miniature): masked language model
18. **Fine-Tune With Less**: LoRA (you are here)
19. [Choosing the Next Word](https://github.com/bhargav0823aus-rgb/choosing-the-next-word): beam search, top-p, speculative decoding
20. [Teach by Preference](https://github.com/bhargav0823aus-rgb/teach-by-preference): DPO

</details>
<!-- /series -->
