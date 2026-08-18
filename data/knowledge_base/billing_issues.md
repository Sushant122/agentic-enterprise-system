# Billing Discrepancies and Duplicate Charges

Root causes historically traced to: (1) the subscription renewal job
double-firing when a plan is changed mid-cycle, and (2) tax calculation
using a stale regional rate table. Prior resolution: proactive refund
issued within 3 business days once a duplicate charge is confirmed
against the payment gateway log, plus a customer-facing apology credit
for cases involving more than one duplicate charge.
