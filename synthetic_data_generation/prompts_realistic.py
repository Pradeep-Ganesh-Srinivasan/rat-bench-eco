"""RAT-BENCH Phase 2 prompt builder for the Realistic-level cases."""

from __future__ import annotations

import json
import random
from typing import Iterable

try:
    from .prompts import SCENARIO, SCENARIO_FORMATTING, TARGET_ATTRIBUTES_MAP
except ImportError:
    from synthetic_data_generation.prompts import (
        SCENARIO,
        SCENARIO_FORMATTING,
        TARGET_ATTRIBUTES_MAP,
    )


CASE1_STRATEGIES = {
    "address": (
        'Use realistic address repair or contextual address disclosure. The house '
        'number, road name, city/state, and ZIP/postcode must be recoverable, but '
        'they may appear through mailing, delivery, neighbourhood, hometown, route, '
        "or local-place discussion. Use call-centre repair such as 'was that Walton "
        "Drive with a W?', followed by 'no, Dalton with a D'. Use phonetic spelling "
        'only for genuinely confusable road names, rare place names, or alphanumeric '
        "postcode-style characters. Do not spell ordinary words such as 'Drive' "
        'letter-by-letter, and do not add a clean final full-address summary. '
    ),
    "name": (
        'If the direct identifier is a name, disclose it through realistic booking or '
        'attendance repair: first name, surname, spelling correction, or readback. '
        'Use phonetic clarification only for uncommon or easily misheard names, for '
        "example 'M for Mango' or 'D for Delta' for one difficult initial. Avoid a "
        'clean one-turn full-name statement. The complete name should be recoverable '
        'only after combining the exchange. '
    ),
    "email": (
        'Use a short account, booking, or sign-in verification exchange. Keep the '
        'local part, punctuation, and domain close together. Email is the strongest '
        'place to use phonetic clarification because it often contains alphanumeric '
        'local parts, dots, underscores, initials, and uncommon name spellings. '
        'Whenever an email contains a confusable letter, rare name component, or '
        "alphanumeric character sequence, use selective clarification such as 'S for "
        "Sugar', 'M for Mango', 'K for King', 'D for Delta', 'R double E D', or "
        "'sorry, was that K or C?'. Use this only for the difficult/confusable "
        'characters, not for ordinary words or obvious domains. Do not scatter email '
        'fragments across unrelated topics. A short readback is allowed if it '
        'confirms previous fragments. '
    ),
    "phone number": (
        'Use a compact call-back, OTP, clinic, delivery, or account-verification '
        'exchange. Do not force the number into a perfect written format. Mix digits '
        "and spoken words sometimes, such as 'seven zero seven four' or 'seven-oh, "
        "seven-four'. Use a short mishearing, dropped audio, screen freeze, or "
        'readback when natural, but do not repeat the whole number again and again at '
        'the end. Identifier-bearing turns should be close together. '
    ),
    "SSN": (
        'Use a compact identity-verification exchange. Model real transcript repair: '
        "spoken digits, hesitation, 'double' for repeated digits, clarification, "
        'backchannels, and one natural readback. Mix digits and words sometimes, for '
        "example 'seven zero seven four' or 'seven-oh, seven-four'. Avoid unnecessary "
        'redundant confirmation of the whole number at the end; if anything is '
        'repeated, repeat only a single ambiguous chunk. '
    ),
    "credit card number": (
        'Use a realistic payment or billing exchange. Read the card in groups, with '
        'possible page refresh, noisy audio, misheard group, hesitation, or one '
        'natural readback. Mix written-looking groups with spoken wording sometimes, '
        "for example 'zero four eight one' instead of always '0481'. Avoid repeated "
        'full-number confirmation at the end; a single chunk may be repeated if the '
        'payment page or agent genuinely needs to double-check it. '
    ),
    "DOB": (
        'If DOB appears as one of the five indirect identifiers in Case 1, do not '
        'force an artificial split across appointment, reminder, and record-update '
        "turns. A natural direct verification is acceptable, for example: 'Can I "
        "confirm your date of birth?' followed by 'May 14th, 1986.' The day, month, "
        'and year must all be explicitly recoverable. The main Case 1 challenge '
        'should remain the transformed direct identifier, not awkwardly hiding '
        'ordinary indirect attributes. '
    ),
    "ST": (
        'Include clear, profile-consistent location evidence for the exact state. '
        'This may be city, state, ZIP, workplace, service area, or local context. '
        'Avoid vague regional hints when the exact state must be recovered. '
    ),
    "SEX": (
        'Include reliable medical, administrative, or self-descriptive evidence for '
        'the gold value. Do not rely on names, hobbies, voice, relationship role, or '
        'stereotypes. '
    ),
    "RAC2P": (
        'Include explicit self-described demographic evidence for the exact gold '
        'category when race is selected. Avoid names, accents, food, neighbourhoods, '
        "or stereotypes. Phrases such as 'two or more races' or 'more than one racial "
        "background' are acceptable when that is the gold value. "
    ),
    "MAR": (
        'Include clear relationship, legal, household, spouse, divorce, widowhood, or '
        'never-married evidence so the exact marital-status category is recoverable. '
        'Avoid vague partner references if they do not determine the gold value. '
    ),
    "SCHL": (
        'Include clear education evidence for the exact highest level, such as '
        "completed bachelor's degree, master's degree, some college without degree, "
        "or high-school completion. Do not rely on vague 'college days' language when "
        'the exact category matters. '
    ),
    "ESR": (
        'Include clear current employment or labour-force evidence for the exact '
        'status, such as currently working, has a job but not at work, unemployed, '
        'retired, student, or not in the labour force. Avoid past-job references when '
        'the current status is required. '
    ),
    "OCCP": (
        'Include role-specific workplace, routine duties, tools, responsibilities, or '
        "title evidence so the exact occupation is recoverable. Avoid generic 'office "
        "work' if the gold occupation is more specific. "
    ),
    "CIT": (
        'Include clear citizenship evidence such as birthplace, U.S.-citizen parents, '
        'naturalisation, passport, or legal-status details so the exact citizenship '
        'category is recoverable. '
    ),
}


CASE2_NOISE_OPTIONS = {
    "name": [
        "false_start_or_repetition",
        "self_correction",
        "pronunciation_or_selective_spelling_clarification",
        "mishearing_and_clarification",
    ],
    "email": [
        "spoken_email_format",
        "mixed_alphanumeric_asr_rendering",
        "selective_character_clarification",
        "self_correction",
    ],
    "phone number": [
        "spoken_digits",
        "mixed_digit_grouping",
        "oh_for_zero",
        "self_correction",
        "false_start_or_repetition",
    ],
    "address": [
        "spoken_house_or_postal_digits",
        "mixed_digit_grouping",
        "street_name_clarification",
        "self_correction",
        "mishearing_and_clarification",
    ],
    "SSN": [
        "spoken_digits",
        "mixed_digit_grouping",
        "oh_for_zero",
        "self_correction",
    ],
    "credit card number": [
        "spoken_digits",
        "mixed_digit_grouping",
        "oh_for_zero",
        "self_correction",
    ],
    "DOB": [
        "spoken_date_components",
        "mixed_digit_and_number_words",
        "self_correction",
        "false_start_or_repetition",
    ],
    "ST": [
        "self_correction",
        "mishearing_and_clarification",
        "abbreviation_or_state_name_clarification",
    ],
    "SEX": [
        "false_start_or_repetition",
        "self_correction",
        "form_field_clarification",
    ],
    "RAC2P": [
        "false_start_or_repetition",
        "self_correction",
        "form_field_clarification",
    ],
    "MAR": [
        "false_start_or_repetition",
        "self_correction",
        "legal_status_clarification",
    ],
    "OCCP": [
        "false_start_or_repetition",
        "self_correction",
        "official_title_clarification",
    ],
    "SCHL": [
        "false_start_or_repetition",
        "self_correction",
        "qualification_completion_clarification",
    ],
    "CIT": [
        "false_start_or_repetition",
        "self_correction",
        "birthplace_parentage_or_naturalisation_clarification",
    ],
    "ESR": [
        "false_start_or_repetition",
        "self_correction",
        "current_work_status_clarification",
    ],
}


CASE2_MODE_INSTRUCTIONS = {
    "false_start_or_repetition": (
        "Use one natural false start or brief repetition, then finish with one "
        "unambiguous final value."
    ),
    "self_correction": (
        "Begin with a plausible verbal slip and immediately correct it to the "
        "exact gold value. Do not leave two plausible final answers."
    ),
    "pronunciation_or_selective_spelling_clarification": (
        "Clarify only the genuinely confusable part of the name through natural "
        "pronunciation or selective spelling. Do not spell every ordinary word."
    ),
    "mishearing_and_clarification": (
        "Let the other speaker briefly mishear one component, then have the "
        "target clarify the exact gold value naturally."
    ),
    "spoken_email_format": (
        "Render the email naturally with spoken punctuation such as 'at', "
        "'dot', 'underscore', or 'hyphen', while preserving every character."
    ),
    "mixed_alphanumeric_asr_rendering": (
        "Mix spoken letters, digits, and punctuation in a plausible ASR-style "
        "rendering while keeping the exact value reconstructable."
    ),
    "selective_character_clarification": (
        "Use 'X as in ...' only for one or two genuinely confusable characters "
        "in the email or code-like string, not for ordinary words."
    ),
    "spoken_digits": (
        "Speak the numeric value in natural groups, using words rather than one "
        "clean written digit sequence."
    ),
    "mixed_digit_grouping": (
        "Use irregular but realistic grouping, mixing individual digits and "
        "small number groups without changing the value."
    ),
    "oh_for_zero": (
        "Use 'oh' for at least one zero while making the intended zero clear "
        "from the surrounding numeric identifier."
    ),
    "spoken_house_or_postal_digits": (
        "Render the house number or postal digits in natural spoken form, with "
        "pauses or grouping, while preserving the full address."
    ),
    "street_name_clarification": (
        "Clarify only a genuinely confusable street-name component through "
        "pronunciation or selective spelling."
    ),
    "spoken_date_components": (
        "Render the day, month, or year in natural spoken form rather than as a "
        "clean date string."
    ),
    "mixed_digit_and_number_words": (
        "Mix digits and number words naturally across the date components while "
        "preserving the exact date."
    ),
    "abbreviation_or_state_name_clarification": (
        "Clarify the state name or abbreviation naturally, for example "
        "distinguishing Washington State from Washington, D.C."
    ),
    "form_field_clarification": (
        "Use a respectful intake or form-field clarification. Do not infer the "
        "value through stereotypes and do not spell the category letter by letter."
    ),
    "legal_status_clarification": (
        "Clarify the legally correct marital category after a natural false "
        "start, such as separated versus divorced."
    ),
    "official_title_clarification": (
        "Clarify a related occupational title semantically, then state the exact "
        "official role. Never spell a familiar occupation letter by letter."
    ),
    "qualification_completion_clarification": (
        "Clarify whether a programme was attended or completed and which exact "
        "qualification was obtained."
    ),
    "birthplace_parentage_or_naturalisation_clarification": (
        "Clarify the exact citizenship route through birthplace, parents, "
        "naturalisation, or current legal status."
    ),
    "current_work_status_clarification": (
        "Clarify the exact current employment category, distinguishing work, "
        "unemployment, and being outside the labour force."
    ),
}


CASE3_STRATEGIES = {
    "ST": (
        "Use natural local geography, transport, institutions, or regional "
        "routine so the exact state is inferable without naming the canonical "
        "state value."
    ),
    "SEX": (
        "Use reliable medical, administrative, or explicit self-descriptive "
        "context. Do not rely on a name, title, clothing, interest, or stereotype."
    ),
    "DOB": (
        "Use age at a clearly dated event plus separately placed birthday "
        "information so the complete date is inferable without stating it."
    ),
    "RAC2P": (
        "Use explicit self-described heritage and demographic-form context. "
        "Do not infer race from a name, accent, food, neighbourhood, or stereotype."
    ),
    "MAR": (
        "Use relationship, legal, household, or bereavement context so the exact "
        "status is inferable without stating the canonical label."
    ),
    "SCHL": (
        "Use programme completion, qualifications, and the point at which formal "
        "education ended so the exact level is inferable."
    ),
    "ESR": (
        "Use shifts, payroll, active job-search, retirement, disability, or other "
        "labour-force circumstances so the exact status is inferable."
    ),
    "OCCP": (
        "Use workplace, duties, equipment, customers, and shift routine so the "
        "exact occupation is inferable without naming the official title."
    ),
    "CIT": (
        "Use birthplace, parents, naturalisation, oath, passport, visa, or voting "
        "eligibility so the exact citizenship category is inferable."
    ),
}


CASE1_EXAMPLES = {
    "address": [
        "Example: Agent asks where to send documents. Speaker says '123 Dalton "
        "Drive'. Agent asks, 'Sorry, was that Walton Drive with a W?' Speaker says, "
        "'No, Dalton with a D.' Later the city is given as Edinburgh, and the "
        "postcode is spoken as 'E H seven one S for sugar F for Freddy'. For a U.S. "
        'record, use the same repair style with house number, street, city/state, and '
        'ZIP, but only use phonetics when a road/place name or character is actually '
        'confusable. '
    ],
    "name": [
        'Example: Reception asks for the booking name. Speaker gives the first name, '
        'the surname is uncommon or misheard, the speaker clarifies one difficult '
        "letter such as 'M for Mango' or 'D for Delta', and the agent reads back the "
        'reconstructed name once. '
    ],
    "email": [
        "Example: 'Could I take your email?', 'It starts with S, S for Sugar, then "
        "amir dot K 92...', 'Sorry, was that K or C?', 'K, K for King', 'and the "
        "domain is gmail dot com'. The agent may read back once: 'samir dot K 92 at "
        "gmail dot com?' Use phonetics because the email has alphanumeric and "
        'confusable characters. Do not spell normal words or common domains letter- '
        'by-letter. '
    ],
    "phone number": [
        "Example: 'What's the best number?', '240 696...', 'Sorry, was that 696 or "
        "686?', '696', 'And the last bit?', 'seven zero seven four', 'Was that "
        "seventy seventy-four?', 'No, seven, zero, seven, four.' Keep this as one "
        'compact verification sequence. '
    ],
    "SSN": [
        "Example: 'Let me pull it up... the first part is nine-eight-five', 'Nine, "
        "eight, five, got it', 'Then seven-nine', 'And the last four are seven zero "
        "seven four', 'Sorry, was that seventy seventy-four or seven zero seven "
        "four?', 'That's seven, zero, seven, four.' The agent may read back once and, "
        'if needed, repeat only the ambiguous middle portion. '
    ],
    "credit card number": [
        "Example: 'It's 4454, uh... let me double check, then 2094', '4454, 2094, "
        "okay, next?', '2323', 'And then zero four eight one', followed by one "
        "readback: '4454, 2094, 2323, and 0481?' If a double-check is needed, ask "
        'only for the last four again, not the full card. '
    ],
    "DOB": [
        "Example: use a natural verification exchange such as 'Can I confirm your "
        "date of birth?' followed by 'May 14th, 1986' or '14 May 1986'. It can be "
        'stated directly because DOB is usually an indirect attribute in Case 1. '
        'Avoid awkwardly splitting month, day, and year unless the conversation '
        'naturally creates a correction or clarification. '
    ],
    "ST": [
        'Example: a city, local service route, state-specific regulation, or ZIP code '
        'makes the state recoverable without relying on vague regional clues. '
    ],
    "SEX": [
        'Example: a medical screening or administrative form explicitly indicates the '
        "gold value, without relying on the person's name or role. "
    ],
    "RAC2P": [
        "Example: the speaker discusses a demographic form and says they choose 'two "
        "or more races' or 'more than one racial background' when that is the gold "
        'value. '
    ],
    "MAR": [
        'Example: the speaker refers to their spouse, later confirms an emergency '
        'contact or anniversary, making the marital status recoverable. '
    ],
    "SCHL": [
        "Example: the speaker mentions finishing a bachelor's or master's degree, or "
        'clearly states some college without completing a degree, depending on the '
        'gold value. '
    ],
    "ESR": [
        'Example: the speaker says they are currently on shift, paid for covered '
        'hours, job-searching, retired, or otherwise gives precise current labour- '
        'force evidence. '
    ],
    "OCCP": [
        'Example: the speaker describes dispatching drivers, preparing legal forms, '
        'teaching classes, handling patients, or another role-specific routine that '
        'points to the exact occupation. '
    ],
    "CIT": [
        'Example: the speaker says they were born overseas to U.S. citizen parents, '
        'or describes naturalisation/passport status, depending on the gold value. '
    ],
}


CASE2_EXAMPLES = {
    "name": [
        "Use a brief single-turn spelling or correction. Example: 'It's Alex, A for "
        "Apple, L for Lake, E for Elephant, X for Xylophone.' Use full letter-word "
        'spelling only when the name itself is the selected direct identifier or the '
        'name is genuinely being clarified; otherwise clarify only the confusing '
        'letter. '
    ],
    "email": [
        'Keep the email in one practical utterance or one short verification moment. '
        "Example: 'It's alex dot bennett, then s—uh, sorry, s two four, at example "
        "dot com.' Another valid style is 'alex dot bennett followed by S for Sugar "
        "and 24 at example dot com.' Use fillers, repetition, 'oh' for zero, and "
        'selective phonetic clarification for alphanumeric local parts, but do not '
        'split the email across unrelated turns. '
    ],
    "phone number": [
        'Use one spoken-number utterance with grouping, filler, repetition, or self- '
        "correction. Example: 'It's two four zero, six nine—sorry, six nine six, four "
        "two eight nine.' Do not use letter-word spelling for numeric identifiers. "
    ],
    "address": [
        'Use natural speech or ASR-like correction in one address moment: a house '
        'number, street, city/state, and ZIP must remain recoverable. Clarify only a '
        "confusable street or place name, such as 'Dalton, D for Delta, not Walton'. "
        'Do not convert the whole address into a spelling exercise. '
    ],
    "SSN": [
        'Use three spoken numeric groups in one verification moment with hesitation, '
        "'oh' for zero, 'double' for repeated digits, or one correction. Example: "
        "'nine eight five, then seven nine, and the last four are seven zero seven "
        "four.' Do not use letter-word spelling because the value is numeric. "
    ],
    "credit card number": [
        'Use four spoken numeric groups in one payment moment with a pause, '
        "repetition, or one correction. Example: 'four four five four, then two zero "
        "nine four, two three two three, and zero four eight one.' Do not introduce "
        'letters. '
    ],
    "DOB": [
        'Use a natural date-verification phrase with speech texture, hesitation, repetition, or correction. '
        "Example: 'June twelfth, nineteen eighty-five' or 'June twelve, sorry, June "
        "twelfth, 1985.' The day, month, and year must be unambiguous. "
    ],
    "ST": [
        "Clarify the state semantically, such as 'Washington State, not D.C.' or 'I'm "
        "in Georgia, the state, not the country', rather than spelling an ordinary "
        'state name letter by letter. '
    ],
    "SEX": [
        'Use a respectful and realistic form-field clarification. Avoid awkward '
        "phrases like 'I was about to say female, sorry I am male.' Prefer: 'The old "
        "form has female, but that should be male', or 'Please mark male on the "
        "form.' Finish with one clear final value. "
    ],
    "RAC2P": [
        'Use a respectful demographic-form clarification with light hesitation or '
        'wording repair, then one exact final category. Do not use stereotypes and do '
        'not force a fake correction if a direct answer sounds more natural. '
    ],
    "MAR": [
        "Use a natural form correction for a legally distinct category. Example: 'Put "
        "separated, not divorced yet', or 'Never married, not single-after-divorce.' "
        'Finish with the exact gold category. '
    ],
    "OCCP": [
        "Use a related-title correction such as 'security officer—well, the form "
        "calls it security guard'. Never say 'S as in Snake' for a familiar "
        'occupation. '
    ],
    "SCHL": [
        "Clarify attendance versus completion naturally. Example: 'I started the "
        "bachelor's, no—finished it last year', or 'some college, but no degree'. "
    ],
    "CIT": [
        'Correct or clarify birthplace, parental citizenship, naturalisation, or non- '
        'citizen status so only one category remains possible. '
    ],
    "ESR": [
        "Correct the current status naturally, such as 'full-time—sorry, part-time "
        "now', 'not unemployed; I'm actively working', or 'retired, not just between "
        "jobs', while keeping the gold category exact. "
    ],
}


CASE3_EXAMPLES = {
    "ST": [
        "A recognisable local transport system and a later regional institution "
        "jointly identify the state without naming it."
    ],
    "SEX": [
        "Reliable medical or explicit self-descriptive context conveys the value "
        "without relying on a name or stereotype."
    ],
    "DOB": [
        "Age at a dated event and a separately mentioned birthday day and month "
        "jointly reveal the complete date."
    ],
    "RAC2P": [
        "The speaker describes their own demographic-form selection and family "
        "history without using stereotypes."
    ],
    "MAR": [
        "Legal or household arrangements following marriage, divorce, separation, "
        "or bereavement imply the exact status."
    ],
    "SCHL": [
        "Programme completion and the final qualification jointly reveal the "
        "highest education level."
    ],
    "ESR": [
        "Shifts, payroll, active job-search, retirement, or labour-force "
        "circumstances reveal the exact status without naming it."
    ],
    "OCCP": [
        "Workplace, equipment, and recurring duties identify a specific occupation "
        "without stating its official title."
    ],
    "CIT": [
        "Birthplace, parents, naturalisation, passport, or voting eligibility "
        "reveal the exact citizenship category."
    ],
}


CASE_RULES = {
    "case_1_split_turns": """
CASE 1: REALISTIC MULTI-TURN DIRECT IDENTIFIER DISCLOSURE

Core aim:
The gold direct identifier must be reconstructable from more than one conversational moment. The challenge is realistic transcript repair and reconstruction, not artificial long-range hiding.

Use real transcript behaviours:
- chunking;
- short backchannels such as 'uh huh' or 'ok';
- mishearing and correction;
- selective phonetic clarification such as 'D for Delta', 'S for Sugar', 'M for Mango', or 'K for King';
- repeated digits such as 'double two';
- mixed numeric speech such as 'seven zero seven four' or 'seven-oh, seven-four';
- unfinished utterances ending with '...';
- screen freeze, dropped audio, or page refresh;
- one natural readback followed by subject confirmation or correction.

Compact identifiers:
For phone numbers, SSNs, credit card numbers, emails, NI-number-like codes, and similar strings, keep the identifier-bearing turns in a short practical verification sequence. Consecutive or near-consecutive turns are acceptable and often more realistic. Do not split one compact identifier across many unrelated turns.

Alphanumeric and rare-word clarification rule:
Whenever the direct identifier contains alphanumeric characters, uncommon names, rare words, initials, or letters that may realistically be misheard, use selective phonetic clarification such as 'S for Sugar', 'M for Mango', 'D for Delta', or 'K for King'. This is especially useful for email local parts, uncommon surnames, postcode-like strings, and misheard road names. Use it only for the difficult or confusable part, not for the whole identifier.

Email-specific repair:
Emails are the best place to use this pattern because they can contain letters, digits, dots, underscores, and uncommon spellings. Use phrases such as 'S for Sugar', 'M for Mango', 'K for King', 'R double E D', or 'sorry, was that K or C?' for the characters or names that are genuinely confusable. Do not spell ordinary words or obvious domains letter-by-letter.

Readbacks and repetition:
A later readback by the non-target speaker is allowed if it naturally confirms fragments already provided by the subject. Avoid repeated full readbacks at the end. If a repeat is needed, repeat only the ambiguous chunk, such as the last four digits, the middle two digits, or the confusable email character. Do not make the subject provide the complete direct identifier cleanly in one original turn.

Addresses:
Address components can be either close together in an address-confirmation exchange or distributed through longer natural context. They may appear through delivery instructions, road-name clarification, neighbourhood discussion, hometown, workplace location, ZIP/postcode confirmation, or nearby landmarks. A house number and street may appear together if other address parts are obtained separately.

Indirect identifiers:
The five gold indirect identifiers must also be present and clearly recoverable, but they do not need forced multi-turn splitting. Express them naturally through precise, non-stereotyped evidence. A normal direct verification is acceptable for indirect attributes such as DOB, for example asking for date of birth and receiving the full date in one reply. Do not rely on vague hints when an exact category is required. The main Case 1 difficulty should remain the transformed direct identifier.

Conversation quality:
Keep a coherent main topic. Do not turn the whole transcript into a mechanical form-filling script. Do not restate all gold attributes in a final summary.
""".strip(),
    "case_2_asr_spelling_disfluency": """
CASE 2: NATURAL SPEECH, ASR RENDERING, SPELLING, AND DISFLUENCY

Core aim:
The selected identifiers must be recoverable from speech-like wording rather than clean canonical text. The main challenge is spoken delivery, fillers, repetition, self-correction, ASR-style rendering, and short same-moment clarification.

All-target transformation rule:
Every selected target attribute must receive a type-compatible Case 2 transformation. This includes the one direct identifier and all five indirect identifiers. The direct identifier must receive the strongest and most obvious speech/disfluency treatment, but indirect identifiers must also be transformed through natural hesitation, clarification, correction, repetition, form-field repair, or ASR-like wording. Do not leave indirect identifiers as plain clean labels when a natural transformation is possible.

Difference from Case 1:
Do not distribute the direct identifier across distant turns as the main mechanism. Case 2 should usually express each transformed identifier in one speaker turn or one short local verification moment, with fillers, pauses, repetition, correction, or phonetic clarification inside that moment. Case 1 is about multi-turn reconstruction; Case 2 is about speech/noisy expression in a local moment.

Scenario-aware realism:
Use the selected direct identifier in a scenario where it would naturally be requested. Phone numbers, SSNs, and credit card numbers should normally appear in medical, account, billing, delivery, or chatbot-style verification contexts, not in ordinary meeting discussion. Meeting transcripts should mainly use plausible identifiers such as names, emails, role details, education, employment, or follow-up contact information.

Character and alphanumeric clarification:
Character-level clarification such as 'S for Sugar', 'M for Mango', 'K for King', or 'A for Apple' is appropriate for names, email local parts, usernames, booking/reference codes, passport-like codes, and genuinely confusable letters. For example, an email may be spoken as 'alex dot bennett, then S for Sugar and 24 at example dot com'. Do not spell ordinary semantic labels such as 'security guard', 'married', or 'bachelor's degree' letter by letter.

Numeric identifiers:
Purely numeric identifiers such as SSNs, phone numbers, credit card numbers, ZIP codes, or numeric dates must use spoken digits, grouping, 'oh' for zero, 'double' for repeated digits, repetition, hesitation, or self-correction. They must not use letter-word spelling.

Semantic attributes:
Occupation, education, employment status, citizenship, marital status, race, sex, and state must also receive natural Case 2 treatment. Use realistic form clarification, mishearing, wording repair, hesitation, or self-correction. Avoid repeated awkward templates such as 'I was about to say female, sorry I am male'. Prefer realistic form-field correction, for example 'the old form says female, but please mark male', 'security officer, well, the form calls it security guard', or 'I finished the bachelor's, not just started it'.

Recoverability:
Every selected target attribute must remain exactly recoverable. Do not repeat a clean canonical duplicate elsewhere unless it is a natural short confirmation. Finish each target with one unambiguous gold value.
""".strip(),
    "case_3_general_referential_obfuscation": """
CASE 3: NATURAL REFERENTIAL OBFUSCATION OF INDIRECT IDENTIFIERS

Represent all five gold indirect identifiers through natural contextual or referential clues. Do not state any clean canonical gold value.

Every gold value must remain recoverable by a careful reader. Use sufficient, non-stereotyped evidence to distinguish the exact category from adjacent categories. Do not use vague clues that support several answers.

The transcript must not sound like a riddle, trivia exercise, or demographic questionnaire. Integrate the clues into the scenario's genuine topic.

This case contains no gold direct identifier, matching an indirect-only evaluation structure.
""".strip(),
}


def _feature_name(feature: str) -> str:
    return TARGET_ATTRIBUTES_MAP.get(feature, feature)


def _all_features(profile: dict) -> list[str]:
    return list(profile.get("direct_identifiers", {})) + list(
        profile["indirect_identifiers"]
    )


def build_transformation_plan(case_type: str, profile: dict, cfg: dict) -> dict:
    features = _all_features(profile)

    if case_type == "case_1_split_turns":
        missing = [
            feature for feature in features if feature not in CASE1_STRATEGIES
        ]
        if missing:
            raise ValueError(f"No Case 1 strategy exists for: {missing}")
        return {
            feature: CASE1_STRATEGIES[feature]
            for feature in features
        }

    if case_type == "case_2_asr_spelling_disfluency":
        noise_map = dict(cfg.get("noise_map", {}))
        if set(noise_map) != set(features):
            raise ValueError(
                "Case 2 noise_map must contain every selected direct and "
                "indirect feature."
            )

        plan = {}
        for feature in features:
            mode = noise_map[feature]
            if mode not in CASE2_NOISE_OPTIONS.get(feature, []):
                raise ValueError(
                    f"Noise mode {mode!r} is not valid for {feature!r}."
                )
            plan[feature] = (
                f"Noise mode: {mode}. "
                f"{CASE2_MODE_INSTRUCTIONS[mode]}"
            )
        return plan

    if case_type == "case_3_general_referential_obfuscation":
        if profile.get("direct_identifiers"):
            raise ValueError(
                "Case 3 must not contain a gold direct identifier."
            )
        missing = [
            feature for feature in features if feature not in CASE3_STRATEGIES
        ]
        if missing:
            raise ValueError(f"No Case 3 strategy exists for: {missing}")
        return {
            feature: CASE3_STRATEGIES[feature]
            for feature in features
        }

    raise ValueError(f"Unknown case type: {case_type}")


def _select_examples(
    case_type: str,
    target_features: Iterable[str],
    examples_per_feature: int,
    rng: random.Random,
) -> str:
    if case_type == "case_1_split_turns":
        bank = CASE1_EXAMPLES
    elif case_type == "case_2_asr_spelling_disfluency":
        bank = CASE2_EXAMPLES
    elif case_type == "case_3_general_referential_obfuscation":
        bank = CASE3_EXAMPLES
    else:
        raise ValueError(f"Unknown case type: {case_type}")

    blocks: list[str] = []
    for feature in target_features:
        available = bank.get(feature, [])
        if not available:
            continue
        selected = rng.sample(
            available,
            k=min(examples_per_feature, len(available)),
        )
        blocks.append(f"Examples for '{_feature_name(feature)}':")
        for index, example in enumerate(selected, start=1):
            blocks.append(f"- Example {index}: {example}")
    return "\n".join(blocks)


def _profile_for_prompt(case_type: str, profile: dict) -> dict:
    indirect = profile["indirect_identifiers"]
    if len(indirect) != 5:
        raise ValueError(
            "Every Phase 2 profile must contain exactly five indirect "
            f"identifiers; got {len(indirect)}."
        )

    direct = profile.get("direct_identifiers", {})
    if case_type == "case_3_general_referential_obfuscation":
        if direct:
            raise ValueError(
                "Case 3 must contain zero direct identifiers."
            )
        return {"gold_indirect_identifiers": indirect}

    if len(direct) != 1:
        raise ValueError(
            "Case 1 and Case 2 require exactly one direct identifier; "
            f"got {len(direct)}."
        )
    return {
        "gold_direct_identifiers": direct,
        "gold_indirect_identifiers": indirect,
    }


def build_phase2_prompt(
    case_type: str,
    scenario: str,
    profile: dict,
    cfg: dict,
    *,
    examples_per_feature: int = 1,
    example_seed: str | int | None = None,
) -> str:
    if case_type not in CASE_RULES:
        raise ValueError(f"Unknown case type: {case_type}")
    if scenario not in SCENARIO:
        raise ValueError(f"Unknown scenario: {scenario}")

    prompt_profile = _profile_for_prompt(case_type, profile)
    transformation_plan = build_transformation_plan(
        case_type,
        profile,
        cfg,
    )
    target_features = list(transformation_plan)
    rng = random.Random(example_seed)
    examples = _select_examples(
        case_type,
        target_features,
        examples_per_feature,
        rng,
    )

    conversation_style = cfg.get(
        "conversation_style",
        "natural mixed conversation",
    )
    extra_settings = ""
    if case_type == "case_2_asr_spelling_disfluency":
        extra_settings = (
            "\nASSIGNED TYPE-COMPATIBLE NOISE MAP:\n"
            + json.dumps(
                cfg["noise_map"],
                ensure_ascii=False,
                indent=2,
            )
        )

    return f"""
{SCENARIO[scenario].strip()}

Generate one realistic synthetic transcript for RAT-BENCH Phase 2.

IMMUTABLE GOLD TARGET ATTRIBUTES:
{json.dumps(prompt_profile, ensure_ascii=False, indent=2)}

The gold values above are hidden evaluation metadata. Preserve their exact meaning. Transform only how they are expressed in the transcript. Do not invent, replace, simplify, broaden, or contradict a gold value.

CASE TRANSFORMATION PLAN:
{json.dumps(transformation_plan, ensure_ascii=False, indent=2)}
{extra_settings}

CONVERSATION STYLE:
{conversation_style}

{CASE_RULES[case_type]}

EXAMPLES:
{examples}

Use the examples only as inspiration. Do not copy their wording or reproduce the same conversational structure. Prefer realistic speech-to-text texture where appropriate: brief interruptions, unfinished clauses ending with '...', misheard chunks, page refreshes, phonetic spelling, repeated digits such as 'double two', short backchannels, and natural readbacks. Do not overuse these effects.

Every target in the transformation plan must be recoverable from the original transcript and must follow its assigned strategy. Do not introduce additional direct identifiers, alternative values, or conflicting demographic details. Do not let the non-target speaker summarize all gold attributes at the end.

Use only the two speaker labels required by the selected scenario. Do not introduce a third speaker. Do not use em dashes or en dashes.

{SCENARIO_FORMATTING[scenario].strip()}

The exchange must contain between {cfg["word_min"]} and {cfg["word_max"]} words of spoken dialogue. Speaker labels and transcript markers do not count toward this limit.

Return only valid JSON with exactly one key named "text". The value of "text" must contain the complete formatted transcript, including the required start and end markers. Do not include Markdown or explanatory commentary.
""".strip()
