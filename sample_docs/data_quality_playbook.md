# Data Quality Playbook

Good data quality is a process, not a one-time cleanup. This playbook describes the dimensions we measure and the checks we automate in every pipeline.

## Dimensions of data quality

Completeness measures whether required fields are filled. Validity checks that values follow the expected format, such as a well-formed email address or a phone number in E.164 format. Uniqueness ensures each real-world entity appears once. Consistency means the same fact agrees across systems, for example the email domain matching the company website. Timeliness measures how fresh the data is compared with the agreed service level.

## Where to check

Validate at ingestion to reject malformed records early, after transformation to catch logic bugs, and before publishing to protect downstream users. Blocking checks stop the pipeline; warning checks only raise alerts.

## Deduplication strategy

Exact matching on a normalized key, such as a lower-cased email, removes obvious duplicates. Fuzzy matching catches near duplicates like spelling variants of a name. Comparing every pair of records is slow on large tables, so use blocking: only compare records that share a key such as the company domain.

## Scoring records

Give each record a quality score, starting at 100 and subtracting penalties for each issue found. Errors such as an invalid email cost more points than warnings such as a role-based address like info@. Scores make it easy to prioritize clean-up work and to filter which records are ready for the CRM.

## Monitoring over time

Store the results of every check run in a table. Dashboards that track failure rates over time reveal slow degradation, such as a vendor feed that gradually stops sending phone numbers, long before users complain.
