"""Run all three parts of Lab Program 6 in sequence."""

import part1_synthetic_memory_task as p1
import part2_gradients_and_clipping as p2
import part3_sentiment_stacked_bidir as p3

if __name__ == "__main__":
    print("=" * 72 + "\nPart 1: Synthetic Memory Task (RNN vs LSTM vs GRU)\n" + "=" * 72)
    p1.main()
    print("\n" + "=" * 72 + "\nPart 2: Vanishing/Exploding Gradients & Clipping\n" + "=" * 72)
    p2.main()
    print("\n" + "=" * 72 + "\nPart 3: Sentiment Classifier (Masking, Stacked & Bidirectional)\n" + "=" * 72)
    p3.main()

