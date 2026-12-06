"""Run all parts of Lab Program 5 (NumPy RNN, BPTT grad check, MFCC digits)."""

import part1_bptt_grad_check as p1
import part2_spoken_digits_and_hidden_states as p2

if __name__ == "__main__":
    print("=" * 72 + "\nPart 1: BPTT Numerical Gradient Verification\n" + "=" * 72)
    p1.main()
    print("\n" + "=" * 72 + "\nPart 2: Spoken Digit Classification (FSDD MFCCs) & Hidden States\n" + "=" * 72)
    p2.main()

