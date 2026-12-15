# Do feature-relationship graphs transfer across languages? A leakage-controlled, pre-specified evaluation of speech emotion recognition with unlabelled speaker calibration

**Authors:** [names, affiliations and ORCID to be completed by the authors]

**Status:** draft for author review. Not submitted. Every number comes from the result records in `research/results/`.

---

## Abstract

Speech emotion recognition (SER) degrades when the speaker, corpus or language changes. Two remedies are attractive: describing speech by the *relationships* between acoustic features, which might vary less across languages than the features themselves, and normalising each speaker against a personal baseline. We evaluate both under a protocol in which no evaluated clip contributes to training, normalisation or calibration. We compare hand-crafted feature-relationship graphs, a temporal graph attention network (TGAT), the eGeMAPS feature set and frozen WavLM embeddings on five acted corpora in four languages (23,720 clips, 578 speakers; English, Canadian French, Bangla and Italian). The cross-language comparisons, the statistical family and the decision rule were fixed before the experiments were run. The graph hypothesis is not supported. In zero-shot language transfer, graph features and eGeMAPS reach the same macro-F1 (0.370 each; difference 0.000, 95% CI −0.024 to +0.025), and graph information does not improve frozen WavLM (0.649 vs 0.652). WavLM transfers much better (0.652), but stays below a reference trained on the target language (0.785). Unlabelled speaker calibration with 10–20 clips helps across languages (+0.086 for WavLM), while 2 clips can hurt. Shrinking the speaker mean towards the training speakers removes most of that harm when training and test languages match, but its benefit is not uniform when the language changes. We also show that normalising test speakers with all their clips, including the evaluated ones, scores 0.025 higher than calibration on 20 separate clips. The code, configurations and result records are provided.

**Keywords:** speech emotion recognition; cross-language transfer; speaker calibration; graph neural networks; self-supervised speech representations; evaluation methodology; negative results

---

## 1. Introduction

Emotion changes how people speak, but so do identity, language, recording channel and text. A classifier that looks accurate on one corpus may have learned any of these. Cross-corpus studies have long reported large drops when the training and test corpora differ [1], and recent benchmarks confirm the problem for pre-trained speech models [2, 3].

This paper examines two ideas that are meant to improve robustness.

The first is to model **relationships between acoustic features**. The absolute pitch or loudness of a voice depends on the speaker and the microphone. How pitch, loudness, jitter and spectral shape move *together* might depend less on them. Graphs are a natural way to express such relationships, and graph models have been used for SER [4, 5].

The second is **personal calibration**: describing each utterance relative to the speaker's usual voice. Speaker normalisation is well established in SER [6]. It also invites a subtle form of leakage. If a speaker's statistics are computed from all of their recordings, they include the recordings being evaluated, even when no speaker is shared between training and test.

We ask:

- **RQ1.** How much of the reported gain from speaker normalisation remains when calibration clips are kept separate from evaluation clips, and how many clips are needed?
- **RQ2.** Do feature-relationship graphs add information to conventional acoustic features and to frozen self-supervised embeddings?
- **RQ3.** Do graphs give more robust emotion information than conventional features when the target **language** is absent from training?

Our hypothesis was that graphs would transfer better. The data do not support it, and we report that result in full.

### 1.1 Research gap and contributions

Each ingredient we use exists in earlier work: speaker normalisation, shrinkage estimators, graph attention, frozen self-supervised encoders and leave-one-corpus-out testing. We do not claim a new architecture or state-of-the-art accuracy. What we add is the following.

1. **A calibration protocol that separates calibration from evaluation clips**, gives training speakers the same k-shot treatment as test speakers, and scores every k on identical clips. With it, we measure the advantage of whole-speaker normalisation over calibration on separate clips (Section 6.1).
2. **An analysis of why few-shot calibration can hurt**, traced to the noisy speaker mean, with a simple shrinkage remedy. The remedy was tested on held-out corpora after being fixed in advance, and its limits are reported (Sections 6.2 and 6.6).
3. **A pre-specified test of cross-language robustness of feature-relationship graphs** against eGeMAPS and frozen WavLM in four languages, with a negative outcome (Section 6.5).
4. **A descriptive measurement of how consistent emotion effects are across corpora** for each feature set, which offers one explanation for the negative result (Section 6.7).

---

## 2. Related work

**Cross-corpus and cross-language SER.** Schuller et al. [1] evaluated acoustic emotion recognition across corpora and normalisation strategies. SER Evals [2] benchmarks pre-trained models in and out of domain on multilingual data, and reports that Whisper outperforms dedicated self-supervised models in cross-lingual SER. EmoBox [3] provides within-corpus results for ten pre-trained models on 32 datasets in 14 languages, and cross-corpus results on four. Mi et al. [7] target the zero-shot cross-lingual setting directly, with supervised contrastive and speaker-adversarial learning. Unlike these works, we keep the encoder frozen and ask a narrower question: whether an explicit relational representation transfers better.

**Graphs for SER.** Shirian and Guha [4] model an utterance as a cycle or line graph whose nodes are speech frames. Liu et al. [5] represent each *feature type* as a node and learn multi-dimensional edges between feature pairs, and evaluate on German and Hungarian data. Our graphs are closest to the second idea, because the nodes are features. They differ in that the nodes are 15 individual descriptors, the edges are measured correlations, and we test transfer to languages absent from training. Graph attention networks were introduced by Veličković et al. [8]; Brody et al. [9] showed that the original form computes only static attention, a limitation that also applies to our layer.

**Speaker normalisation.** Busso et al. [6] estimate normalisation parameters from a speaker's neutral speech, detected iteratively without labels. Gat et al. [10] remove speaker characteristics from self-supervised features by adversarial learning. Pepino et al. [11] study frozen wav2vec 2.0 embeddings for SER and also report speaker-dependent normalisation. We estimate statistics from a small, separate set of unlabelled clips and study how many are needed.

**Leakage.** Kapoor and Narayanan [12] document leakage as a wide cause of irreproducible results in machine-learning-based science. For SER, Baah-Mensah and Asamoah Owusu [13] retrained published models with and without shared speakers and found accuracy drops of 6.9 to 63.1 percentage points. They also identify normalisation over test utterances as a leakage route, but do not isolate its size. Our comparison does this while holding the speaker split fixed.

**Self-supervised speech representations.** WavLM [14] is pre-trained on English speech with masked prediction and denoising. We use it as a frozen feature extractor.

---

## 3. Data

| Corpus | Language | Clips | Speakers | Type |
|---|---|---|---|---|
| RAVDESS (speech) [15] | North American English | 1,440 | 24 | Acted, professional |
| CREMA-D [16] | English | 7,442 | 91 | Acted |
| CaFE [17] | Canadian French | 936 | 12 | Acted |
| SUBESCO [18] | Bangla | 7,000 | 20 | Acted |
| Emozionalmente [19] | Italian | 6,902 | 431 | Acted, crowd-sourced amateurs |
| **Total** | | **23,720** | **578** | |

All corpora are public. They use a small set of fixed sentences, so evaluation is speaker-independent but **not text-independent**. The original labels were mapped to four moods before any experiment: neutral and (RAVDESS) calm → *calm*; happiness and surprise → *happy/excited*; sadness → *sad/down*; anger, fear and disgust → *stressed/upset*. Mapping surprise to a positive mood is a convention that we did not validate. Classes are imbalanced, so we report macro-F1 as the main metric and unweighted average recall (UAR) as the second.

Audio is converted to 16 kHz mono. Frame-level features are computed after trimming silence at 30 dB and peak normalisation.

---

## 4. Methods

### 4.1 Frame-level descriptors

For each 10 ms frame we compute $N = 15$ descriptors: fundamental frequency (YIN, 65–450 Hz), jitter, loudness, shimmer, zero-crossing rate, spectral centroid, bandwidth, roll-off, flatness, and MFCCs 1–6. Jitter and shimmer are frame-level approximations, not clinical measurements. An utterance is then a matrix $F \in \mathbb{R}^{N \times L}$ with $L$ frames.

**Plain features (34).** Mean and standard deviation of each descriptor, and four timing values (voiced fraction, pause fraction, onset rate, duration).

### 4.2 Feature-relationship graph

Each descriptor is a node. The signed relationship between descriptors $i$ and $j$ is their Pearson correlation over the utterance:

$$C_{ij} = \mathrm{corr}(F_{i,:},\, F_{j,:}).$$

The graph $G$ has an edge of weight $|C_{ij}|$ wherever $|C_{ij}| \ge 0.3$. The **graph features (183)** are: the 105 signed correlations $C_{ij}$, $i<j$; weighted degree, weighted clustering coefficient and eigenvector centrality for each node (45); density and number of connected components (2); the slope and standard deviation of each node's mean over 0.5 s windows (30); and the mean absolute change of the correlations between the two halves of the utterance (1).

The last two groups describe change over time and are not relational in a strict sense. The edge-only subset (105) is therefore analysed separately in Section 6.7.

### 4.3 Temporal graph attention network (TGAT)

The utterance is divided into at most $T=16$ windows of 0.5 s with a 0.25 s hop. In window $t$, node $i$ has the input $x_{t,i} \in \mathbb{R}^5$ (mean, standard deviation, minimum, maximum, net change) and $C^{(t)}$ holds the correlations in that window. Nodes are embedded as $h_{t,i} = W_{in} x_{t,i} + u_i$, where $u_i$ is a learned node identity. Two attention layers (4 heads, 64 units) follow. For one head:

$$e^{(t)}_{ij} = \mathrm{LeakyReLU}\!\left(a_s^\top W h_{t,i} + a_d^\top W h_{t,j}\right) + \beta\,\bigl|C^{(t)}_{ij}\bigr|,
\qquad
\alpha^{(t)}_{ij} = \frac{\exp e^{(t)}_{ij}}{\sum_{m} \exp e^{(t)}_{im}},$$

$$h'_{t,i} = \mathrm{LayerNorm}\!\left(h_{t,i} + \mathrm{ELU}\Bigl(\sum_j \alpha^{(t)}_{ij} W h_{t,j}\Bigr)\right).$$

The scalar $\beta$ is learned and controls how much the measured correlation biases attention. Attention pooling over nodes gives one vector per window. A bidirectional GRU and attention pooling over windows give the utterance vector for a two-layer classifier. Training uses AdamW (learning rate 3·10⁻³, weight decay 10⁻³), batch size 128, 40 epochs with cosine decay, balanced class weights, label smoothing 0.05 and light input noise. The epoch is chosen on about 10% of the *training* speakers.

### 4.4 Reference systems

- **eGeMAPS** [20]: 88 functionals (eGeMAPSv02) from openSMILE [21].
- **Support vector machine (SVM):** RBF kernel, $C=10$, balanced class weights, standardised inputs; used for the plain, graph, plain + graph and eGeMAPS features. Gradient boosting is included in the English experiments.
- **Frozen WavLM** [14], Base+ and Large. For each hidden layer we take the mean and standard deviation over frames. A softmax-weighted sum over layers with learned weights feeds a 256-unit hidden layer (or a linear classifier). The encoder is never updated.
- **Fusion:** *early*, where graph features are concatenated with the WavLM vector; *late*, the unweighted average of class probabilities. We did not tune fusion weights, because the only labelled data available for it would have been evaluation data.

All hyperparameters were fixed before the leakage-controlled experiments and were not tuned in them. The graph features, SVM and TGAT were inherited from an earlier version of this project, in which configurations had been compared on the same English corpora. The English scores of the hand-crafted systems may therefore be slightly optimistic. The other three languages were not used in that development.

### 4.5 Speaker calibration

Let $R_s$ be $k$ calibration clips of speaker $s$, with feature mean $\bar{x}_s$ and variance $v_s$. Features are normalised as $z = (x - \mu_s)/\sigma_s$ with

$$\mu_s = \frac{k\,\bar{x}_s + m_0\,\mu_0}{k + m_0}, \qquad
\sigma_s^2 = \frac{k\,v_s + n_0\,v_0}{k + n_0}.$$

Here $v_0$ is the average within-speaker variance and $\mu_0$ the average speaker mean of the **training** speakers of the split. We use $n_0 = 5$. $m_0 = 0$ (no mean shrinkage) was the original setting, and $m_0 = 5$ was introduced by the ablation in Section 6.2. For TGAT the same rule is applied to window vectors.

The protocol has four rules.

1. A pool of 20 clips per speaker (10 for Emozionalmente) is drawn at random, without using labels. The pool is removed from evaluation for **every** $k$, including $k=0$. All values of $k$ are therefore scored on the same clips.
2. Test speakers are normalised with the first $k$ clips of their pool only.
3. Training speakers are normalised with $k$ randomly drawn clips of their own, so that training and test features have the same noise.
4. At $k=0$, features are standardised with statistics of the training clips.

We call results with $k>0$ *few-shot speaker calibration*. They are not zero-shot speaker results. No model weight is updated and no label of a target speaker is used. The random draw does assume that calibration clips cover a mix of emotions.

---

## 5. Experimental protocol

**English experiments.** Six-fold cross-validation grouped by speaker on RAVDESS + CREMA-D (6,582 evaluated clips).

**Same-language multilingual experiments.** The same procedure inside CaFE, SUBESCO and Emozionalmente.

**Cross-language experiments.** Each language in turn is the target and is absent from training. English comprises both English corpora. We distinguish:

- *Zero-shot language transfer:* the target language is absent from training, $k=0$.
- *Few-shot speaker calibration:* as above, with $k$ unlabelled clips per target speaker.
- *Same-language reference:* speaker-grouped cross-validation inside the target language, scored on the same clips.

RAVDESS and CREMA-D are also used as leave-one-corpus-out targets. No labelled target-language clip is used for training, early stopping or selection.

**Randomness.** Three calibration draws. Neural models average the probabilities of two training seeds.

**Statistics.** Confidence intervals come from a speaker-level bootstrap within each corpus (2,000 resamples). Paired comparisons use a speaker-level permutation test (5,000 permutations) with Holm correction inside each family. For the cross-language family the statistic is macro-F1 averaged over the four target languages and three draws. Inference is conditional on these four languages, because languages were not resampled.

**Pre-specification.** The confirmatory calibration test (6 tests) and the cross-language family (11 tests) were committed to version control before any corresponding run. The English comparison family (16 tests) was written to a configuration file before its analysis, but after the underlying scores were known, and was committed together with the results; it should be read with that in mind. The cross-language decision rule was: *the graph hypothesis is supported only if graph features or TGAT significantly exceed eGeMAPS in zero-shot transfer **and** the loss from same-language to cross-language is significantly smaller for graph features than for eGeMAPS.* These are time-stamped internal records, not registrations with an external registry.

**Controls.** Training on permuted labels gives chance-level results in English (macro-F1 0.231 at $k=0$) and across languages (UAR 0.249). Automated tests check that changing evaluation features or labels cannot alter calibration statistics or predictions.

---

## 6. Results

### 6.1 Separating calibration from evaluation clips (RQ1)

On identical English clips, the SVM on plain + graph features scores 0.600 without calibration, 0.644 with 20 separate calibration clips, and 0.669 when each test speaker is normalised with *all* of their clips, including those evaluated. The difference between the last two is 0.025 (95% CI 0.018 to 0.033, $p_{Holm}=0.003$).

This gap should be read as the advantage of the whole-speaker procedure and not as pure leakage. That procedure also uses more clips per speaker (about 60–82 instead of 20). What is clear is that it describes a situation that cannot occur for a new utterance.

Calibration itself is useful: the gain from $k=0$ to $k=20$ is +0.044 (SVM), +0.055 (TGAT + SVM) and +0.048 (WavLM Large), each with $p_{Holm}=0.003$.

### 6.2 Very few calibration clips can hurt, and why

Without mean shrinkage, two calibration clips *reduce* macro-F1 by 0.072 for WavLM Large (95% CI −0.088 to −0.056). All systems show the dip (Table 1), so it comes from the calibration and not from the features. A mean estimated from two clips partly encodes the emotion of those clips.

Shrinking the mean towards the training speakers ($m_0=5$) removes the dip (Figure 1): at $k=2$ it adds +0.070 (SVM) and +0.080 (WavLM Base+), and at $k=20$ it changes nothing. Variance shrinkage is also necessary. Without it the SVM falls by 0.203 at $k=2$.

Because this ablation was run on the English evaluation folds, we tested the setting on the three other corpora after fixing the hypothesis. At the smallest $k$, $m_0=5$ was better in 5 of 6 tests after correction (+0.023 to +0.102). The exception, CaFE with the SVM, pointed the same way (+0.031, $p_{Holm}=0.257$).

![Figure 1](figures/fig1_calibration.png)

**Figure 1.** English, speaker-independent: macro-F1 against the number of unlabelled calibration clips, with and without shrinkage of the speaker mean. Dotted line: no calibration. Error bars (SD over three calibration draws) are mostly smaller than the markers.

### 6.3 Same-language comparison of representations (RQ2)

**Table 1.** English, speaker-independent, macro-F1 (mean of three calibration draws, $m_0=0$). All cells use the same 6,582 clips.

| System | k = 0 | k = 2 | k = 5 | k = 10 | k = 20 |
|---|---|---|---|---|---|
| SVM, plain | 0.565 | 0.497 | 0.552 | 0.586 | 0.609 |
| SVM, graph | 0.560 | 0.494 | 0.543 | 0.574 | 0.592 |
| SVM, plain + graph | 0.600 | 0.532 | 0.587 | 0.617 | 0.644 |
| TGAT | 0.564 | 0.531 | 0.573 | 0.597 | 0.613 |
| TGAT + SVM | 0.617 | 0.566 | 0.614 | 0.646 | 0.672 |
| WavLM Base+ | 0.772 | 0.711 | 0.781 | 0.812 | 0.830 |
| WavLM Large | **0.800** | **0.729** | **0.792** | **0.830** | **0.849** |

Graph features alone do not exceed plain features. Together they are better than either, and TGAT adds +0.028 to the SVM at $k=20$ (95% CI 0.022 to 0.035). Frozen WavLM Large exceeds the best hand-crafted system by +0.177 (0.164 to 0.190).

**Graphs add nothing measurable to WavLM.** Early fusion changes macro-F1 by −0.002 (−0.006 to +0.002) at $k=20$. Unweighted late fusion with the SVM lowers it by 0.015 (−0.021 to −0.008).

### 6.4 The pattern holds in other languages

With training and testing inside each corpus, WavLM Large reaches 0.713 (CaFE), 0.811 (SUBESCO) and 0.822 (Emozionalmente) at $k=0$, against 0.451, 0.601 and 0.528 for the SVM on plain + graph features.

### 6.5 Cross-language transfer (RQ3)

**Table 2.** Zero-shot language transfer ($k=0$), macro-F1. The target language is absent from training.

| System | English | French | Bangla | Italian | Mean | Same-language reference |
|---|---|---|---|---|---|---|
| SVM, plain (34) | 0.287 | 0.404 | 0.282 | 0.329 | 0.325 | 0.509 |
| SVM, graph (183) | 0.340 | 0.433 | 0.343 | 0.364 | 0.370 | 0.509 |
| SVM, plain + graph (217) | 0.330 | 0.481 | 0.366 | 0.366 | 0.386 | 0.545 |
| SVM, eGeMAPS (88) | 0.316 | 0.444 | 0.370 | 0.349 | 0.370 | 0.541 |
| TGAT | 0.342 | 0.441 | 0.329 | 0.342 | 0.363 | 0.498 |
| WavLM Base+ | 0.505 | 0.719 | 0.639 | 0.608 | 0.618 | — |
| WavLM Large, linear head | 0.504 | 0.784 | 0.675 | 0.552 | 0.629 | — |
| WavLM Large | 0.524 | **0.809** | **0.692** | **0.584** | **0.652** | 0.785 |
| WavLM Large + graph (early) | 0.528 | 0.796 | 0.692 | 0.580 | 0.649 | — |
| WavLM Large + TGAT (late) | **0.589** | 0.720 | 0.660 | 0.580 | 0.637 | — |
| Permuted training labels | 0.205 | 0.159 | 0.242 | 0.195 | 0.200 | — |

**Table 3.** Pre-specified tests. Δ is the macro-F1 difference averaged over four languages.

| | Comparison | Δ [95% CI] | $p_{Holm}$ |
|---|---|---|---|
| P1 | Graph vs eGeMAPS, zero-shot | +0.000 [−0.024, +0.025] | 1.000 |
| P2 | Plain + graph vs plain, zero-shot | +0.060 [+0.043, +0.076] | 0.002 |
| P3 | TGAT vs eGeMAPS, zero-shot | −0.006 [−0.028, +0.018] | 1.000 |
| P4 | WavLM-L + graph vs WavLM-L, zero-shot | −0.003 [−0.012, +0.005] | 1.000 |
| P5 | WavLM-L + TGAT vs WavLM-L, zero-shot | −0.015 [−0.025, −0.005] | 0.400 |
| P6 | WavLM-L vs eGeMAPS, zero-shot | +0.282 [+0.259, +0.308] | 0.002 |
| P7 | WavLM-L: largest k vs k = 0 | +0.086 [+0.074, +0.099] | 0.002 |
| P8 | eGeMAPS: largest k vs k = 0 | +0.080 [+0.064, +0.098] | 0.002 |
| P9 | WavLM-L: $m_0$ = 5 vs 0, smallest k | +0.057 [+0.045, +0.068] | 0.002 |
| P10 | WavLM-L: $m_0$ = 5 vs 0, largest k | +0.003 [−0.001, +0.008] | 1.000 |
| P11 | Smaller cross-language loss: graph vs eGeMAPS | +0.033 [+0.006, +0.060] | 0.133 |

**The graph hypothesis is not supported.** Neither graph features (P1) nor TGAT (P3) exceed eGeMAPS. P11 points in the predicted direction, since graph features lose 0.139 and eGeMAPS 0.172 when the language changes, but it is not significant after correction. It is also partly a floor effect: graph features lose less because they start lower. Neither form of fusion improves WavLM (P4, P5). For P5 the bootstrap interval excludes zero while the permutation test does not reject ($p=0.080$ uncorrected), so we do not claim that this fusion is harmful.

There is one positive result for graphs. Added to the small plain set, they help (P2, +0.060). They carry some transferable information, but not more than a standard 88-dimensional set.

![Figure 2](figures/fig2_transfer.png)

**Figure 2.** Macro-F1 averaged over four target languages when the target language is absent from training (blue circles) and when training on other speakers of the same language (orange squares). Dotted line: permuted training labels.

**Language-specific errors.** WavLM Large fails differently in each language (Figure 3). English *sad* has a recall of 0.27 and is mostly predicted as *calm* (0.45). In Italian, *happy* is often predicted as *stressed* (0.27); in Bangla the reverse happens (0.27). English is the hardest target, and French the easiest. The French zero-shot score (0.809) even exceeds its same-language reference (0.707). That reference is trained on only ten speakers, so training-set size and language are confounded in this comparison.

![Figure 3](figures/fig3_confusion.png)

**Figure 3.** Zero-shot language transfer, frozen WavLM Large: confusion matrices normalised by true class.

### 6.6 Calibration across languages

Unlabelled calibration remains useful when the language changes. With the largest $k$, WavLM Large rises from 0.652 to 0.738 (P7) and eGeMAPS from 0.370 to 0.450 (P8). The gain of WavLM on French alone is small and uncertain (+0.014, 95% CI −0.013 to +0.052).

Mean shrinkage behaves differently from the same-language case. On average $m_0=5$ helps at the smallest $k$ (P9) and is neutral at the largest (P10). For English targets, however, it *reduces* the WavLM score at larger $k$ (−0.024 at $k=20$, 95% CI −0.029 to −0.018, uncorrected). The shrinkage target $\mu_0$ then comes from other languages and corpora and can be a poor prior. We had listed this as a risk before the experiment.

A separate streaming simulation on the English corpora also limits the claim. Here a speaker's baseline grows with every earlier clip, and the fused system (gradient boosting + TGAT) uses no baseline until 15 clips, or 60 windows for TGAT, have been heard. Starting calibration early with shrinkage did not improve on this simple rule (0.668 vs 0.675; difference −0.007, 95% CI −0.014 to 0.000, $p=0.051$).

### 6.7 How consistent are emotion effects across corpora?

For each feature and mood we computed a speaker-centred standardised difference between that mood and the rest, and correlated these effect vectors between corpora. This analysis uses the labels of all corpora. It is descriptive, and no model depends on it.

| Feature set | Mean correlation between languages | Split-half correlation within a corpus |
|---|---|---|
| eGeMAPS (88) | 0.64 | 0.90 |
| Plain (34) | 0.59 | 0.92 |
| Graph, edges only (105) | 0.45 | 0.84 |
| Graph (183) | 0.41 | 0.82 |

Emotion effects on feature *relationships* agree less across languages than effects on the features themselves. Their lower split-half reliability may explain part of the difference. This is the opposite of the assumption behind the graph hypothesis and is consistent with the transfer results.

Inside frozen WavLM, the learned layer weights favour middle layers (Large: 9–12 of 24). Using only the last layer costs about 0.06 macro-F1, whereas uniform layer weights do as well as learned ones.

---

## 7. Discussion

**Why might the graphs not transfer?** Correlations are computed on utterances of a few seconds, so each edge is a noisy estimate. The edges also depend on phonetic content, because the spectral descriptors move together according to the sounds being spoken, and these differ by language. Section 6.7 is consistent with this account but does not prove it.

**What should practitioners take from this?** With frozen WavLM available, the graph features tested here add nothing measurable. If only light features are feasible, graph features improve on simple statistics but match eGeMAPS, which is standard and smaller. Unlabelled calibration is worthwhile if 10 or more clips are available. With fewer, the mean should be shrunk, and shrinkage should be checked when the training languages differ from the target.

**What should evaluators take from this?** Speaker-disjoint splits are necessary but not sufficient. Papers that use speaker normalisation should state which clips provide the statistics and whether those clips are also scored.

## 8. Limitations

- **Acted speech only.** All corpora contain acted emotions. We could not test natural speech, because IEMOCAP and MSP-Podcast require agreements that were not in place. Real-world performance is likely to be lower.
- **Language is confounded with corpus.** Except for English, each language is represented by one corpus, with its own recording conditions, actors and sentences.
- **Few languages.** Four languages do not support statements about languages in general.
- **Text dependence.** The corpora reuse a small set of sentences across speakers.
- **Unequal training sizes.** Same-language and cross-language models are trained on different amounts of data. This affects every comparison between them, including P11.
- **One graph design.** We tested one set of descriptors, one correlation measure, one threshold and one attention model. Other graph designs may behave differently.
- **Frozen encoder, untuned models.** Fine-tuning could change the absolute scores and possibly the value of fusion.
- **Pre-training exposure.** We do not know whether WavLM's pre-training data overlap with these corpora.
- **Label mapping.** Merging to four moods hides distinctions, in particular among anger, fear and disgust.
- **Small corpora.** CaFE has 12 speakers, so its estimates are uncertain.

## 9. Ethical considerations

We used only existing public corpora and recruited no participants. The models predict an acted category, not what a person feels. Errors differ by language and class, so such a system could treat groups of speakers unequally. The models should not be used for diagnosis, hiring, policing, or to monitor people without their consent. A calibration baseline is personal data derived from the voice and should be stored and deleted accordingly. RAVDESS and CaFE are licensed for non-commercial use, and this applies to models trained on them.

## 10. Conclusion

Under a protocol that separates calibration from evaluation and fixes the comparisons in advance, feature-relationship graphs did not transfer across languages better than eGeMAPS and did not improve frozen WavLM. Frozen WavLM transferred best but lost 0.133 macro-F1 against the same-language reference. Ten to twenty unlabelled clips per speaker recovered part of that loss, and very short calibration needs care. Tests on spontaneous speech, with several corpora per language, are the most important next step.

## Data and code availability

Code, configuration files, per-run result records, statistics and tests are in the project repository (branch `research/leakage-free-ser`) [URL to be confirmed by the authors]. Audio is not redistributed. Corpora must be obtained from their owners. Section 11 lists the commands.

## 11. Reproduction

| Result | Configuration | Command |
|---|---|---|
| Table 1, Section 6.1 | `research/configs/phase2.json`, `phase3.json` | `research/phase2_run.py`, `research/phase3_run.py` |
| Fusion in English | `phase4.json` | `research/phase4_run.py` |
| English statistics and ablations | `phase5.json` | `research/phase5_stats.py`, `research/phase5_ablate.py` |
| Section 6.4, confirmatory test | `phase6.json` | `research/phase6_run.py` |
| Tables 2–3, Sections 6.5–6.7 | `phase7.json` | `research/phase7_run.py`, `research/phase7_stats.py` |
| Streaming simulation | `phase9.json` | `research/phase9_sim.py` |
| Figures | — | `paper/make_figures.py` |

Environment: Python 3.12.10, PyTorch 2.11.0 (CUDA 12.8), scikit-learn 1.10.0, librosa 1.0.1, openSMILE 2.6.0; one laptop GPU with 8 GB.

## Declarations

Author contributions, funding, competing interests and acknowledgements: [to be completed by the authors]. **Use of AI tools:** an AI coding assistant (Claude, Anthropic) was used to write code, run the experiments and draft this text under the authors' direction. The authors must review the work, take responsibility for it, and adapt this statement to the rules of the chosen journal.

## References

1. B. Schuller, B. Vlasenko, F. Eyben, M. Wöllmer, A. Stuhlsatz, A. Wendemuth, G. Rigoll. Cross-corpus acoustic emotion recognition: variances and strategies. *IEEE Transactions on Affective Computing* 1(2), 119–131, 2010. doi:10.1109/T-AFFC.2010.8
2. M. Osman, D. Z. Kaplan, T. Nadeem. SER Evals: In-domain and out-of-domain benchmarking for speech emotion recognition. *Interspeech 2024*. arXiv:2408.07851
3. Z. Ma, M. Chen, H. Zhang, Z. Zheng, W. Chen, X. Li, J. Ye, X. Chen, T. Hain. EmoBox: Multilingual multi-corpus speech emotion recognition toolkit and benchmark. *Interspeech 2024*. arXiv:2406.07162
4. A. Shirian, T. Guha. Compact graph architecture for speech emotion recognition. *ICASSP 2021*, 6284–6288. doi:10.1109/ICASSP39728.2021.9413876
5. X. Liu, J. Lin, C. Wang. Graph-based multi-feature fusion method for speech emotion recognition. arXiv:2406.07437, 2024
6. C. Busso, S. Mariooryad, A. Metallinou, S. Narayanan. Iterative feature normalization scheme for automatic emotion detection from speech. *IEEE Transactions on Affective Computing* 4(4), 386–397, 2013. doi:10.1109/T-AFFC.2013.26
7. J. Mi, D. Ma, T. Toda. Learning emotion-discriminative representations for zero-shot cross-lingual speech emotion recognition. Accepted to *Interspeech 2026*. arXiv:2606.06200
8. P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò, Y. Bengio. Graph attention networks. *ICLR 2018*. arXiv:1710.10903
9. S. Brody, U. Alon, E. Yahav. How attentive are graph attention networks? *ICLR 2022*. arXiv:2105.14491
10. I. Gat, H. Aronowitz, W. Zhu, E. Morais, R. Hoory. Speaker normalization for self-supervised speech emotion recognition. *ICASSP 2022*. arXiv:2202.01252
11. L. Pepino, P. Riera, L. Ferrer. Emotion recognition from speech using wav2vec 2.0 embeddings. *Interspeech 2021*, 3400–3404. doi:10.21437/Interspeech.2021-703
12. S. Kapoor, A. Narayanan. Leakage and the reproducibility crisis in machine-learning-based science. *Patterns* 4(9), 100804, 2023. doi:10.1016/j.patter.2023.100804
13. P. Baah-Mensah, D. Asamoah Owusu. Beyond accuracy: What are speech emotion recognition models learning? arXiv:2610.33952, 2026
14. S. Chen, C. Wang, Z. Chen, Y. Wu, S. Liu, Z. Chen, J. Li, N. Kanda, T. Yoshioka, X. Xiao, J. Wu, L. Zhou, S. Ren, Y. Qian, Y. Qian, J. Wu, M. Zeng, X. Yu, F. Wei. WavLM: Large-scale self-supervised pre-training for full stack speech processing. *IEEE Journal of Selected Topics in Signal Processing* 16(6), 1505–1518, 2022. doi:10.1109/JSTSP.2022.3188113
15. S. R. Livingstone, F. A. Russo. The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS). *PLOS ONE* 13(5), e0196391, 2018. doi:10.1371/journal.pone.0196391
16. H. Cao, D. G. Cooper, M. K. Keutmann, R. C. Gur, A. Nenkova, R. Verma. CREMA-D: Crowd-sourced emotional multimodal actors dataset. *IEEE Transactions on Affective Computing* 5(4), 377–390, 2014. doi:10.1109/TAFFC.2014.2336244
17. P. Gournay, O. Lahaie, R. Lefebvre. A Canadian French emotional speech dataset. *Proc. 9th ACM Multimedia Systems Conference*, 399–402, 2018. doi:10.1145/3204949.3208121
18. S. Sultana, M. S. Rahman, M. R. Selim, M. Z. Iqbal. SUST Bangla Emotional Speech Corpus (SUBESCO): An audio-only emotional speech corpus for Bangla. *PLOS ONE* 16(4), e0250173, 2021. doi:10.1371/journal.pone.0250173
19. F. Catania, J. W. Wilke, F. Garzotto. Emozionalmente: A crowdsourced corpus of simulated emotional speech in Italian. *IEEE Transactions on Audio, Speech and Language Processing* 33, 1142–1155, 2025. doi:10.1109/TASLPRO.2025.3540662
20. F. Eyben, K. R. Scherer, B. W. Schuller, J. Sundberg, E. André, C. Busso, L. Y. Devillers, J. Epps, P. Laukka, S. S. Narayanan, K. P. Truong. The Geneva Minimalistic Acoustic Parameter Set (GeMAPS) for voice research and affective computing. *IEEE Transactions on Affective Computing* 7(2), 190–202, 2016. doi:10.1109/TAFFC.2015.2457417
21. F. Eyben, M. Wöllmer, B. Schuller. openSMILE: The Munich versatile and fast open-source audio feature extractor. *Proc. 18th ACM International Conference on Multimedia*, 1459–1462, 2010. doi:10.1145/1873951.1874246
