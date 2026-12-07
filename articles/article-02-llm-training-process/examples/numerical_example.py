"""One exact causal-token training step on a tiny embedding and vocabulary head."""

from math import exp, isclose, log


def loss_and_probabilities(embedding, weights, target):
    logits = [sum(x * w for x, w in zip(embedding, row)) for row in weights]
    maximum = max(logits)
    exponentials = [exp(value - maximum) for value in logits]
    total = sum(exponentials)
    probabilities = [value / total for value in exponentials]
    return maximum + log(total) - logits[target], probabilities


def gradients(embedding, weights, target):
    _, probabilities = loss_and_probabilities(embedding, weights, target)
    logit_gradient = [value - (index == target) for index, value in enumerate(probabilities)]
    weight_gradient = [[gradient * value for value in embedding] for gradient in logit_gradient]
    embedding_gradient = [
        sum(gradient * row[column] for gradient, row in zip(logit_gradient, weights))
        for column in range(len(embedding))
    ]
    return embedding_gradient, weight_gradient


def numerical_gradient(values, index, measure, step=1e-5):
    left, right = values.copy(), values.copy()
    left[index] -= step
    right[index] += step
    return (measure(right) - measure(left)) / (2 * step)


def main():
    embedding = [1.0, -1.0]
    weights = [[0.5, 0.0], [0.0, 0.5], [0.0, 0.0]]
    target, rate = 2, 0.1
    before, probabilities = loss_and_probabilities(embedding, weights, target)
    embedding_gradient, weight_gradient = gradients(embedding, weights, target)

    def loss_for_embedding(candidate):
        return loss_and_probabilities(candidate, weights, target)[0]

    for index, gradient in enumerate(embedding_gradient):
        estimate = numerical_gradient(embedding, index, loss_for_embedding)
        assert isclose(estimate, gradient, abs_tol=1e-8)

    for row_index, row in enumerate(weights):
        def loss_for_row(candidate):
            candidate_weights = weights.copy()
            candidate_weights[row_index] = candidate
            return loss_and_probabilities(embedding, candidate_weights, target)[0]

        for column, gradient in enumerate(weight_gradient[row_index]):
            estimate = numerical_gradient(row, column, loss_for_row)
            assert isclose(estimate, gradient, abs_tol=1e-8)

    next_embedding = [value - rate * gradient for value, gradient in zip(embedding, embedding_gradient)]
    next_weights = [
        [value - rate * gradient for value, gradient in zip(row, row_gradient)]
        for row, row_gradient in zip(weights, weight_gradient)
    ]
    after, next_probabilities = loss_and_probabilities(next_embedding, next_weights, target)
    assert after < before
    print(f"Before: loss={before:.6f}, probabilities={[round(p, 6) for p in probabilities]}")
    print(f"After:  loss={after:.6f}, probabilities={[round(p, 6) for p in next_probabilities]}")
    print("Finite differences agree with all eight analytical gradients.")


if __name__ == "__main__":
    main()
