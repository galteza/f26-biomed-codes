Nagoya University G30 International Graduate Program\
Fall 2026\
Biomedical Measurement, Control and Machine Learning

ALTEZA Gabriel Pascua\
282658015

# Exercise 7-3/8-1: Bayes Theorem

A disease has a known prevalence of 0.1%. Test A is available for this disease. If a person is infected, the test returns a positive result with a probability of 98%. Even if a person is not infected, the test returns a positive result (a false positive) with a probability of 1%. If a person tests positive, calculate the probability that the person is actually infected.

Let $P$ = Positive, $N$ = Negative, $I$ = Infected, and $U$ = Uninfected. The conditional probabilities and prior probabilities are:

## Test A

| Probability | Uninfected ($U$) | Infected ($I$) |
| --- | --- | --- |
| Negative test ($N$) | $P(N\|U)=0.99$ | $P(N\|I)=0.02$ |
| Positive test ($P$) | $P(P\|U)=0.01$ | $P(P\|I)=0.98$ |
| Prior probability | $P(U)=0.999$ | $P(I)=0.001$ |

Therefore, the required probability is calculated by:

$P(I|P) = \frac{P(P|I)}{P(U)P(P|U)+P(I)P(P|I)} \cdot P(I) = \frac{0.98}{0.999\cdot0.01+0.001\cdot0.98}\cdot 0.001 =0.089334...$

Therefore, the required probability is: $8.93$%

# Exercise 261126 

A person who tested positive using Test A in Exercise 8-1 became concerned and took a second test, Test B. The result of Test B was also positive. Calculate the probability that this person is infected. Test B returns a positive result with a probability of 97% for an infected person, and its false-positive rate is 4%. Show the complete solution, including the calculation process, and submit it as a PDF through the TACT. 

<b>Hint:</b> Person already tested positive using Test A. Therefore, the prior probabililty differs from that in Exercise 8-1. Here, the probability of infection is the posterior probability calculated in Exercise 8-1: $p(I|P)=0.089$. Consequently, the probability of being uninfected is $1-0.089=0.911$.

## Test B

| Probability | Uninfected ($U$) | Infected ($I$) |
| --- | --- | --- |
| Negative test ($N$) | $P(N\|U)=0.96$ | $P(N\|I)=0.03$ |
| Positive test ($P$) | $P(P\|U)=0.04$ | $P(P\|I)=0.97$ |
| Prior probability | $P(U)=0.910666$ | $P(I)=0.089334$ |

Therefore, the chances that the person is infected is calculated as:

$P(I|P) = \frac{P(P|I)}{P(U)P(P|U)+P(I)P(P|I)} \cdot P(I) = \frac{0.97}{0.910666\cdot0.04+0.089334\cdot0.97}\cdot 0.089334 =0.70404...$

Therefore, the probability that the person is infected is now: $70.40$%
