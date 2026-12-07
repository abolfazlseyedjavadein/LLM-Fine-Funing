(() => {
    const examples = document.querySelectorAll("[data-training-step]");

    for (const example of examples) {
        const rate = example.querySelector("input");
        const output = example.querySelector("output");
        const embedding = [1, -1];
        const weights = [[0.5, 0], [0, 0.5], [0, 0]];
        const target = 2;

        const probabilities = (vector, matrix) => {
            const logits = matrix.map(row => row.reduce((sum, value, i) => sum + value * vector[i], 0));
            const offset = Math.max(...logits);
            const exponentials = logits.map(value => Math.exp(value - offset));
            const denominator = exponentials.reduce((sum, value) => sum + value, 0);
            return exponentials.map(value => value / denominator);
        };

        const before = probabilities(embedding, weights);
        const logitGradient = before.map((value, i) => value - Number(i === target));
        const embeddingGradient = embedding.map((_, column) =>
            weights.reduce((sum, row, i) => sum + row[column] * logitGradient[i], 0));

        const render = () => {
            const learningRate = rate.valueAsNumber;
            const updatedEmbedding = embedding.map((value, i) => value - learningRate * embeddingGradient[i]);
            const updatedWeights = weights.map((row, i) =>
                row.map((value, j) => value - learningRate * logitGradient[i] * embedding[j]));
            const after = probabilities(updatedEmbedding, updatedWeights)[target];
            output.textContent = `Learning rate ${learningRate.toFixed(2)}. Urgent probability ${after.toFixed(6)}. Loss ${(-Math.log(after)).toFixed(6)} nats.`;
        };

        rate.addEventListener("input", render);
        render();
        example.hidden = false;
    }
})();
