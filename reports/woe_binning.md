# Grouping Borrower Information Into Bands

## Purpose

This step turns each borrower's values, such as income, debt-to-income ratio, and credit score, into groups. Each group gets a score that reflects how often loans in the group defaulted. The step keeps the features whose groups separate defaulted loans from repaid ones. The groups are set on the training loans (2007-2014) and applied unchanged to later loans.

## Method

A numeric feature is cut into groups with equal numbers of loans. Small groups are merged into a neighbour, and groups are merged further until default rates move in one direction. Missing values get a group of their own. A feature is kept if its information value, a measure of how well its groups separate the two outcomes, is at least 0.02.

## Results

- 27 of 103 candidate features were kept.
- The largest information values belong to int_rate (0.32) and grade (0.32), which restate LendingClub's own grading. The credit score follows at 0.11.
- Debt-to-income ratio has an information value of 0.047. Its lowest group, up to a ratio of about 7, has a default rate of 8.4% and is flat. The low-ratio pattern found in Notebook 4 does not show up in the raw data, and the grouping does not remove it.
- Six settings for the number and size of groups were compared on 2015 loans. None beat the current setting (AUC 0.704), so it was kept.
- Groups keep the same order of risk in 2015. The score of a group can move by up to 0.2 between years.

## Limits

The scores describe how a single feature relates to default with nothing else held fixed. They do not show what would happen to a borrower's risk if a feature changed. Income, debt-to-income ratio, and credit score are related to one another, so the scores overlap. The two credit score columns are the same information twice. Models and reports built on the previous version of these files need to be rebuilt.
