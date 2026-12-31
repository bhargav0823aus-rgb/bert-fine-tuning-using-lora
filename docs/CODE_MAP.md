# Code map: Fine-Tune With Less

Every file, class, method and function in this project: what it does, and why it is there.

![Code map](code-map.png)


## Files

| File | What it is for | Uses |
|---|---|---|
| [lora.py](../src/smalltune/lora.py) | LoRA itself, written from scratch. | nothing else here |
| [model.py](../src/smalltune/model.py) | BERT with one extra layer, and four ways to train it. | [lora.py](#lorapy) |
| [evaluate.py](../src/smalltune/evaluate.py) | Trains with every method and compares the results. | [groups.py](#groupspy), [lora.py](#lorapy), [model.py](#modelpy) |
| [groups.py](../src/smalltune/groups.py) | Works out which training snippets were cut from the same sentence. | nothing else here |
| [plots.py](../src/smalltune/plots.py) | Draws the pictures. | nothing else here |
| [download.py](../download.py) | Fetches the public data this project uses. | nothing else here |

## lora.py

LoRA itself, written from scratch.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`class LoRA`](../src/smalltune/lora.py#L18) | Wraps a frozen layer and learns a small correction beside it | The heart of this project | `add_lora` |
| [`.__init__()`](../src/smalltune/lora.py#L19) | Freezes the layer and creates two thin tables, A and B | B starts at zero, so at first nothing changes | runs when you create one |
| [`.change()`](../src/smalltune/lora.py#L28) | Multiplies A and B into one table as large as the original | Merging needs the correction in this full shape | `.merge()`, `.unmerge()` |
| [`.forward()`](../src/smalltune/lora.py#L32) | Adds the correction to the layer's output | Learning only changes A and B | runs when you call the object, as in `x(...)` |
| [`.merge()`](../src/smalltune/lora.py#L37) | Adds the correction into the big table | The model is then as fast as before | the tests, or you |
| [`.unmerge()`](../src/smalltune/lora.py#L44) | Subtracts the correction from the big table again | Brings back the original model, so you can swap one skill for another | the tests, or you |
| [`add_lora()`](../src/smalltune/lora.py#L50) | Freezes a model and wraps the chosen layers | One call prepares a whole BERT | `build` in model.py |
| [`learnable()`](../src/smalltune/lora.py#L66) | Lists the numbers that will change | Used for training, counting and saving | `main` in evaluate.py, `save_small`, `train` in evaluate.py |
| [`save_small()`](../src/smalltune/lora.py#L70) | Saves only what was learned | A file of a few megabytes in place of hundreds | `main` in evaluate.py |

## model.py

BERT with one extra layer, and four ways to train it.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`class Judge`](../src/smalltune/model.py#L9) | BERT plus a layer that decides between two answers | The same for every method | `build` |
| [`.__init__()`](../src/smalltune/model.py#L10) | Puts a new layer with two outputs on top of BERT | BERT has no output for "positive or negative", so this part always has to learn | runs when you create one |
| [`.forward()`](../src/smalltune/model.py#L14) | Reads a review and scores both answers | Used for training and testing | runs when you call the object, as in `x(...)` |
| [`build()`](../src/smalltune/model.py#L18) | Prepares a model for one method | Decides which numbers are allowed to learn | `main` in evaluate.py |

## evaluate.py

Trains with every method and compares the results.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`load()`](../src/smalltune/evaluate.py#L21) | Reads the reviews and their labels | From the SST-2 data set | `main` |
| [`pad()`](../src/smalltune/evaluate.py#L26) | Fills short reviews up to the same length | A table needs rows of equal length | `right`, `train` |
| [`right()`](../src/smalltune/evaluate.py#L33) | Says which reviews were judged correctly | Used for checking and testing | `main` |
| [`train()`](../src/smalltune/evaluate.py#L44) | Trains whatever is allowed to learn | The same steps for every method | `main`, `right` |
| [`share_in_few_directions()`](../src/smalltune/evaluate.py#L67) | Measures how simple the change made by full training was | Tests the idea behind LoRA | `main` |
| [`main()`](../src/smalltune/evaluate.py#L73) | Runs nine versions and saves the results | Produces the numbers in the README | you, from the command line |

## groups.py

Works out which training snippets were cut from the same sentence.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`group_by_sentence()`](../src/smalltune/groups.py#L10) | Gives every snippet a group number, shared by all snippets of one sentence | Pieces of one sentence must not land in both training and checking, or the check is far too easy | `main` in evaluate.py |

## plots.py

Draws the pictures.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`picture()`](../src/smalltune/plots.py#L14) | Draws the big table and the two thin ones | Shows how little LoRA adds | `main` |
| [`main()`](../src/smalltune/plots.py#L33) | Draws the picture and the comparison | Produces the pictures in the README | you, from the command line |

## download.py

Fetches the public data this project uses.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`main()`](../download.py#L13) | Downloads each file once, and stops if a file is larger than expected | The data belongs to others, so it is fetched from them and not stored here | you, from the command line |

## Tests

Each test checks one promise that the code makes.

**[test_smalltune.py](../tests/test_smalltune.py)**

- At the start nothing changes
- Correction by hand
- Merging gives the same answers and can be undone
- Only the right numbers learn
- Training changes the correction and not bert
- A wrong layer name is reported
- Share in few directions
