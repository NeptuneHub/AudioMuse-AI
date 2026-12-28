# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Structural guards for the setup wizard's Machine Learning Models section.

There is no javascript runner in this repo, so the section that lets a user switch
each analysis model on or off is pinned by reading the template and setup.js as
sources: the section sits between Authentication and the advanced parameters, every
switchable model carries the hidden input that submits its config flag, MusiCNN is
shown as always on, the names carry no tooltip (the "What it does" list under each
model replaced it), and the flags are removed from the advanced list so no value is
rendered twice.

Main Features:
* The section is rendered under Authentication and before the advanced parameters
* Every model flag is submitted through a hidden input that carries the flag name
* MusiCNN is a checked, disabled switch with no flag to submit
* No model name carries a tooltip any more; the list under the model explains it
* The flags are no longer listed in ADVANCED_SECTIONS nor rendered as leftovers
* The Lyrics from Audio switch is locked whenever the GTE Lyrics switch is off
* Smart Fade Advanced is the last model, ships off and is locked while the
  Neural Fingerprint switch is off
* A boolean advanced field saved as 'True' counts as unchanged, so Save sends only
  what the user changed
"""

import os
import re

REPO_ROOT = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
)

MODEL_FLAGS = ('CLAP_ENABLED', 'LYRICS_ENABLED', 'LYRICS_ASR_ENABLE', 'NEURAL_FINGERPRINT_ENABLED', 'SMART_FADE_ADVANCED')

MODELS = ('musicnn', 'clap', 'lyrics', 'whisper', 'neural-fingerprint', 'smart-fade-advanced')


def _read(rel_path):
    with open(os.path.join(REPO_ROOT, rel_path), encoding='utf-8') as handle:
        return handle.read()


def _template():
    return _read(os.path.join('templates', 'setup.html'))


def _setup_js():
    return _read(os.path.join('static', 'setup.js'))


def _section(template):
    match = re.search(
        r'<section class="section" id="ml-models-section">(.*?)</section>',
        template,
        re.DOTALL,
    )
    assert match, 'the Machine Learning Models section is missing from setup.html'
    return match.group(0)


def _row(section, model):
    match = re.search(
        r'<div class="ml-model-row[^"]*" data-model="' + re.escape(model) + r'">(.*?)<div class="ml-model-switch">(.*?)</div>\s*</div>',
        section,
        re.DOTALL,
    )
    assert match, 'no row for model ' + model
    return match.group(1), match.group(2)


def test_the_section_sits_between_authentication_and_the_advanced_parameters():
    template = _template()
    section = _section(template)
    auth_at = template.index('<h2>Authentication</h2>')
    section_at = template.index(section)
    advanced_at = template.index('<details id="advanced-config">')
    assert auth_at < section_at < advanced_at
    assert '<h2>Machine Learning Models</h2>' in section
    assert 'Turning a model off also turns off every feature that depends on it' in section


def test_every_model_flag_is_submitted_through_a_hidden_input_named_after_it():
    section = _section(_template())
    for flag in MODEL_FLAGS:
        hidden = 'type="hidden" id="%s" name="%s"' % (flag, flag)
        assert hidden in section, flag + ' has no hidden input'
        switch = 'type="checkbox" id="ml-model-'
        assert re.search(switch + r'[a-z-]+" data-flag="' + flag + '"', section), flag + ' has no switch'


def test_musicnn_is_a_checked_disabled_switch_with_no_flag():
    section = _section(_template())
    info, switch = _row(section, 'musicnn')
    assert 'checked disabled' in switch
    assert 'data-flag' not in switch
    assert 'type="hidden"' not in switch
    assert 'Always on' in switch
    assert 'is-locked' in re.search(r'<div class="ml-model-row[^"]*" data-model="musicnn">', section).group(0)


def test_no_model_name_carries_a_tooltip_any_more():
    section = _section(_template())
    for forbidden in ('info-tooltip', 'tooltip-text', 'info-icon', 'label-with-tooltip'):
        assert forbidden not in section, forbidden + ' is still used in the Machine Learning Models section'
    for model in MODELS:
        info, _switch = _row(section, model)
        assert re.search(r'class="ml-model-name">[A-Za-z ]+</(span|label)>', info), model + ' has no plain name'


def test_the_flags_are_no_longer_rendered_in_the_advanced_list():
    source = _setup_js()
    sections = source[source.index('var ADVANCED_SECTIONS'):source.index('var ADVANCED_OTHER_TITLE')]
    for flag in MODEL_FLAGS:
        assert "'%s'" % flag not in sections, flag + ' is still listed in ADVANCED_SECTIONS'
    match = re.search(r'var ML_MODEL_FLAGS = \[(.*?)\];', source)
    assert match
    listed = re.findall(r"'([A-Z_]+)'", match.group(1))
    assert tuple(listed) == MODEL_FLAGS
    load = source[source.index('function loadSetupData'):source.index('function saveCurrentServerValues')]
    filter_match = re.search(r'visibleAdvancedData = (.*?);', load, re.DOTALL)
    assert filter_match
    assert '!ML_MODEL_FLAGS.includes(f.name)' in filter_match.group(1)
    assert 'renderModelSwitches(advancedData)' in load


def test_the_switches_write_true_or_false_into_the_hidden_input_and_remember_the_original():
    source = _setup_js()
    render = source[source.index('function renderModelSwitches'):source.index('function buildAdvancedFieldRow')]
    assert 'hidden.dataset.originalValue = current' in render
    assert 'hidden.value = current' in render
    assert "checkbox.checked = current === 'true'" in render
    assert "hidden.value = checkbox.checked ? 'true' : 'false'" in render


def test_the_whisper_switch_is_locked_whenever_the_lyrics_switch_is_off():
    source = _setup_js()
    start = source.index('function updateModelSwitchDependencies')
    body = source[start:source.index('function renderModelSwitches')]
    assert "modelSwitchFor('LYRICS_ENABLED')" in body
    assert "modelSwitchFor('LYRICS_ASR_ENABLE')" in body
    assert 'whisper.disabled = !lyricsOn' in body
    assert "classList.toggle('is-locked', !lyricsOn)" in body


def test_smart_fade_advanced_is_the_last_model_ships_off_and_is_locked_while_the_neural_fingerprint_is_off():
    section = _section(_template())
    rows = re.findall(r'<div class="ml-model-row[^"]*" data-model="([a-z-]+)">', section)
    assert rows[-1] == 'smart-fade-advanced'
    _info, switch = _row(section, 'smart-fade-advanced')
    assert 'name="SMART_FADE_ADVANCED" value="false"' in switch
    source = _setup_js()
    body = source[source.index('function updateModelSwitchDependencies'):source.index('function renderModelSwitches')]
    assert "modelSwitchFor('SMART_FADE_ADVANCED')" in body
    assert 'advanced.disabled = !neuralOn' in body
    assert "classList.toggle('is-locked', !neuralOn)" in body


def test_a_disabled_switch_is_greyed_out_by_the_shared_stylesheet():
    css = _read(os.path.join('static', 'style.css'))
    rule = re.search(r'\.toggle-switch input:disabled \+ \.toggle-slider \{(.*?)\}', css, re.DOTALL)
    assert rule
    assert 'opacity' in rule.group(1)
    assert 'cursor: not-allowed' in rule.group(1)


def test_neural_fingerprint_ships_off_in_config_and_the_wizard_agrees_until_a_saved_value_arrives():
    config_source = _read('config.py')
    assert 'os.environ.get("NEURAL_FINGERPRINT_ENABLED", "false")' in config_source
    section = _section(_template())
    _info, switch = _row(section, 'neural-fingerprint')
    assert 'name="NEURAL_FINGERPRINT_ENABLED" value="false"' in switch
    for flag in ('CLAP_ENABLED', 'LYRICS_ENABLED', 'LYRICS_ASR_ENABLE'):
        assert 'name="%s" value="true"' % flag in section
    source = _setup_js()
    render = source[source.index('function renderModelSwitches'):source.index('function buildAdvancedFieldRow')]
    assert "normalizeFlagValue(hidden.defaultValue, 'true')" in render
    assert 'normalizeFlagValue(field.default, shipped)' in render
    assert 'normalizeFlagValue(field.value, fallback)' in render


def test_an_untouched_boolean_advanced_field_is_not_sent_again_whatever_the_case_of_its_saved_value():
    source = _setup_js()
    field = source[source.index('function createInputField'):source.index('function normalizeFlagValue')]
    assert "normalized = normalizeFlagValue(raw, '')" in field
    assert ("input.dataset.originalValue = field.type === 'boolean' ? normalizeFlagValue(original, original) : original"
            in field)
    collect = source[source.index('function collectConfigFromForm'):source.index('function testConnection')]
    assert 'if (original !== undefined && value === original)' in collect
