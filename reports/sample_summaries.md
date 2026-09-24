# Sample Borrower Risk Summaries

Twelve loans spread across the predicted-risk range (Notebook 10's stratified sample). Every reason code was checked against `SENTENCE_TEMPLATES` before generation; all twelve needed the LLM fallback (Notebook 12, Section 3).

**Loan 119201** (source: `llm_fallback`)

This borrower has an estimated default probability of 3.2%, driven mainly by loan term, recent account activity, credit sub-grade, credit score, and total revolving credit limit; recommendation: approve.

**Loan 187674** (source: `llm_fallback`)

The borrower has an estimated default probability of 4.3%, driven mainly by recent account-opening activity, recent credit inquiries, high bankcard utilization on some accounts, and overall revolving credit limit; recommendation: approve.

**Loan 112853** (source: `llm_fallback`)

The borrower has an estimated default probability of 5.4%, driven mainly by home ownership status, total high credit limit, average account balance, time since the most recent bankcard account, and credit score; overall risk is low, so the recommendation is to approve.

**Loan 207816** (source: `llm_fallback_rejected`)

Based on your application, we estimate a 6.7% probability of default based on multiple credit factors. Recommendation: approve.

**Loan 197396** (source: `llm_fallback_rejected`)

Based on your application, we estimate a 7.8% probability of default based on multiple credit factors. Recommendation: approve.

**Loan 228650** (source: `llm_fallback`)

This borrower has an estimated default probability of 9.0%, driven mainly by annual income, debt-to-income ratio, recent credit inquiries, home ownership status, and loan term; recommendation: approve.

**Loan 148013** (source: `llm_fallback`)

This borrower has an estimated default probability of 10.5%, driven mainly by annual income, debt-to-income ratio, recent credit inquiries, home ownership status, and total high credit limit; recommendation: approve.

**Loan 63249** (source: `llm_fallback`)

This borrower has an estimated default probability of 12.1%, driven mainly by credit grade, assigned interest rate, loan term, total high credit limit, and income verification status; recommendation: approve.

**Loan 221946** (source: `llm_fallback`)

This borrower has an estimated default probability of 14.0%, driven mainly by the assigned interest rate, credit grade, recent account openings, debt-to-income ratio, and time since the most recent bankcard account was opened; recommendation: approve.

**Loan 91989** (source: `llm_fallback_rejected`)

Based on your application, we estimate a 16.3% probability of default based on multiple credit factors. Recommendation: manual review.

**Loan 216600** (source: `llm_fallback`)

This borrower has an estimated default probability of 19.4%, driven mainly by the assigned interest rate, credit grade, debt-to-income ratio, home ownership status, and loan term; recommend manual review before final decision.

**Loan 3686** (source: `llm_fallback`)

This borrower has an estimated default probability of 24.6%, driven mainly by the assigned interest rate, credit grade, recent account openings, recent credit inquiries, and annual income; recommend manual review.

