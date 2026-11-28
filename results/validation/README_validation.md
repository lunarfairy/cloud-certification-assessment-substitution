# Expert Validation Packet for the Exam-Blueprint Audit (Study 1)

`validation_packet_blank.csv` lists 79 of the 189 statements of the AWS Certified Solutions Architect -- Associate (SAA-C03) exam guide (version 1.1) in random order. They form a stratified sample:

- 46 statements on which the deterministic verb-rule coder and the adjudicated model codes disagree about selected-response observability (D3);
- 13 further statements whose highest stated cognitive process was coded Create;
- 20 statements drawn at random from the remaining 130.

## Instructions for Raters

1. Read Supplementary Material Section S1 (codebook, dimensions D1–D7) and the description of the course's design component before coding. Code each statement together with its task statement (`task_title`).
2. Code every dimension independently, without consulting the released codes, the other rater, or any language model. Use the code labels exactly as defined in Supplementary Material Section S1; multi-label dimensions (D4, D5) are comma-separated.
3. Use `notes` for statements you find ambiguous. Two raters with experience of cloud architecture teaching or the certification are recommended.
4. Agreement with the released codes is computed with Krippendorff's alpha (nominal for D1, D4, D5 labels; ordinal for D2, D3, D6, D7) after both raters have finished, using `validation_key_do_not_share_with_raters.csv`, which holds the adjudicated codes (D1–D7), the rule-coder codes for process (R2) and observability (R3), and the stratum. Report results by stratum, because the sample over-represents disputed statements.

The key file must not be given to raters.
