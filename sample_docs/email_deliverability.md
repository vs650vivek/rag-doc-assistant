# Email Deliverability for B2B Outreach

Deliverability is the share of sent emails that reach the inbox rather than bouncing or landing in spam. For outbound sales teams it depends mostly on list quality and sender reputation.

## Verify addresses before sending

A hard bounce happens when an address does not exist. A high bounce rate tells mailbox providers that the sender uses a poor list and damages sender reputation. Verify lists before every campaign: check syntax, confirm the domain has MX records, and, where the mail server allows it, perform an SMTP check that the mailbox exists without sending a message. Keep bounce rates below about 2 percent.

## Catch-all domains

Some company mail servers accept mail for any address on the domain, so SMTP checks cannot confirm whether a specific mailbox exists. Mark these addresses as risky rather than valid, and send to them in smaller batches.

## Remove risky address types

Disposable addresses from throwaway services rarely belong to real buyers. Role-based addresses such as sales@ or info@ are shared inboxes that often have lower engagement and higher complaint rates. Spam traps are addresses used by providers to catch senders with poorly maintained lists; old, unverified lists are the main way senders hit them.

## Authenticate the sending domain

Publish SPF and DKIM records and a DMARC policy for the sending domain so receiving servers can confirm the mail is legitimate. Since 2024 Google and Yahoo require bulk senders to authenticate mail and to offer one-click unsubscribe.

## Warm up new domains

A brand-new sending domain has no reputation. Increase daily volume gradually over several weeks, starting with the most engaged contacts, and watch bounce and spam complaint rates closely.
