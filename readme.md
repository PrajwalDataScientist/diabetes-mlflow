# 🧠 Text Generation with RNN (LSTM)

This project demonstrates how to build a **Recurrent Neural Network (RNN)** using **Long Short-Term Memory (LSTM)** layers to generate text.  
It learns from a dataset (`data.txt`) and predicts the next word in a sequence, producing sentences similar to the training data.

---

## 📖 What is an RNN?

A **Recurrent Neural Network (RNN)** is a type of neural network designed for **sequential data** like text, speech, or time-series.  
Unlike normal neural networks, RNNs keep a **memory of previous inputs**, making them suitable for predicting the "next step" in a sequence.

### 🔑 Key Ideas:
- **Sequential Data** → RNNs process input one step at a time.
- **Hidden State** → Stores information from previous steps (like short-term memory).
- **Shared Weights** → Same weights are applied at every time step, making RNNs efficient for sequences.

---

## 🔧 Why LSTM?

Standard RNNs suffer from the **vanishing gradient problem** → they forget long-term dependencies.  
**Long Short-Term Memory (LSTM)** units solve this using gates:
- **Forget Gate** → decides what to throw away from memory.
- **Input Gate** → decides what new info to store.
- **Output Gate** → decides what part of memory to output.

This makes LSTMs great for tasks like:
- Text generation
- Machine translation
- Speech recognition


---

## 🚀 Workflow of This Project

### 1. Data Preparation
1. Load text from `data.txt`.
2. Convert to lowercase for uniformity.
3. Use **Keras Tokenizer** to map words → integers.
4. Build **n-gram sequences** for training:

5. Pad sequences so they are the same length.

---

### 2. Model Architecture
We build a sequential model:

1. **Embedding Layer**  
- Converts words into dense vectors (100 dimensions).  
- Example: `"dog"` → `[0.1, -0.4, 0.8, ...]`.

2. **LSTM Layer (150 units)**  
- Captures sequence patterns and context.

3. **Dropout (0.2)**  
- Reduces overfitting.

4. **LSTM Layer (100 units)**  
- Adds deeper sequence learning.

5. **Dense Layer (Softmax)**  
- Outputs probability distribution over all words → predicts the next word.

---

### 3. Training
- Loss function: **Categorical Crossentropy** (multi-class classification).
- Optimizer: **Adam**.
- Metrics: **Accuracy**.
- Train for ~100 epochs for good results.

```python
model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
model.fit(X, y, epochs=100, verbose=1)

📊 Key Learnings

RNNs are good for sequential tasks, but LSTMs are better at handling long-term dependencies.

Training requires a lot of text data — the more data, the better the model.

Temperature sampling helps balance between repetition and creativity.
