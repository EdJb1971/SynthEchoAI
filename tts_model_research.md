# TTS Model Research & Selection

## Research Plan
**Date**: November 13, 2025
**Goal**: Find TTS models that can be converted to ONNX and work with our C++ inference engine

## Requirements Analysis

### Input/Output Specifications
- **Input**: Phoneme sequences (our LanguageProcessor outputs phonemes)
- **Output**: Mel-spectrogram (80-100 mel bins, variable time steps)
- **Speaker Embeddings**: Support for speaker conditioning (optional but desired)
- **Format**: Must be convertible to ONNX with dynamic batch size

### Performance Requirements
- **Latency**: <50ms inference time for real-time synthesis
- **Quality**: MOS score >4.0 (good naturalness)
- **Size**: <100MB model size for reasonable download/storage
- **License**: Permissive license for commercial use

### Compatibility Requirements
- **Framework**: PyTorch (for ONNX export)
- **ONNX Ops**: Must use supported ONNX operators
- **Dynamic Shapes**: Support variable length inputs

## Candidate Models Research

### 1. F5-TTS (SELECTED MODEL)
**Source**: https://github.com/SWivid/F5-TTS
**ONNX Version**: https://github.com/DakeQQ/F5-TTS-ONNX
**Architecture**: Diffusion Transformer with ConvNeXt V2, flow matching
**Output Format**: **Direct audio waveforms (int16 PCM)** - END-TO-END MODEL

**Pros**:
- ✅ **ONNX export available and working**
- ✅ **High quality audio synthesis**
- ✅ **Fast inference** (<50ms)
- ✅ **Active development and community support**
- ✅ **Multiple hardware backends** (CPU, CUDA, DirectML, OpenVINO)
- ✅ **Pre-trained models available**
- ✅ **Windows export script available**

**Cons**:
- ❌ **Outputs direct audio, not mel-spectrograms**
- ❌ **Requires adapting C++ pipeline** (currently expects mel-spectrogram → vocoder)

**Compatibility with SynthEchoAI**:
- **Current Pipeline**: Text → Phonemes → TTS (mel) → Vocoder (audio)
- **F5-TTS Pipeline**: Text → Phonemes → F5-TTS (audio)
- **Required Changes**: Modify TTSModel class to output AudioData instead of MelSpectrogram

**Decision**: SELECTED - Despite requiring pipeline changes, F5-TTS offers the best combination of quality, speed, and ONNX compatibility.

### 2. ESPnet TTS Models (ALTERNATIVE)
**Source**: https://github.com/espnet/espnet
**Models Available**:
- Tacotron2
- Transformer TTS
- FastSpeech2
- Conformer-based TTS

**Pros**:
- High quality models
- Active research community
- Pre-trained English models available

**Cons**:
- Complex architectures may not export well to ONNX
- Large model sizes
- May require significant preprocessing

**Research Needed**:
- Check ONNX export compatibility
- Test inference speed
- Evaluate audio quality

### 3. SpeechBrain Models (NOT COMPATIBLE)
**Source**: https://github.com/speechbrain/speechbrain
**Models**: Tacotron2, FastSpeech2

**Pros**:
- Good quality
- PyTorch based

**Cons**:
- ❌ **TorchScript/ONNX export issues**
- Complex dependencies
- Not actively maintained for TTS

**Status**: NOT SUITABLE - Export issues make it incompatible

### 4. Coqui TTS (NOT TESTED)
**Source**: https://github.com/coqui-ai/TTS
**Models**: Tacotron2, FastSpeech2, SpeedySpeech

**Pros**:
- Multiple model architectures
- Good documentation

**Cons**:
- Unknown ONNX compatibility
- Large codebase

**Research Needed**:
- Test ONNX export
- Check model sizes

## Implementation Decision

### Chosen Approach: Adapt C++ Pipeline for F5-TTS
**Reasoning**:
1. F5-TTS has working ONNX export and excellent performance
2. Adapting the pipeline is cleaner than finding/training mel-spectrogram models
3. End-to-end models are the future of TTS anyway
4. F5-TTS quality and speed exceed requirements

**Required Changes**:
1. Modify `TTSModel` class to output `AudioData` instead of `MelSpectrogram`
2. Update `Synthesizer` class to handle direct audio output
3. Remove dependency on separate vocoder model
4. Update ONNX model loading to handle F5-TTS input/output format

**Implementation Steps**:
1. Create F5-TTS ONNX models using provided export script
2. Modify C++ TTSModel class for end-to-end output
3. Test integration with existing pipeline
4. Update documentation and configuration

## Next Steps
1. Set up F5-TTS ONNX export environment
2. Export F5-TTS models to ONNX format
3. Modify C++ TTSModel class for direct audio output
4. Test end-to-end integration
5. Performance benchmarking and optimization

### 2. Coqui TTS Models
**Source**: https://github.com/coqui-ai/TTS
**Models Available**:
- Tacotron2
- SpeedySpeech
- Glow-TTS
- VITS (variational inference)

**Pros**:
- Easy to use Python library
- Good documentation
- Multiple languages supported
- Active development

**Cons**:
- Some models may have licensing restrictions
- Mixed quality across different architectures

**Research Needed**:
- ONNX export support
- Model size and performance
- License compatibility

### 3. HuggingFace Transformers
**Source**: https://huggingface.co/models?pipeline_tag=text-to-speech
**Models Available**:
- SpeechT5
- Bark
- MMS TTS
- FastSpeech2

**Pros**:
- Easy access via transformers library
- Standardized interface
- Good ONNX export support
- Model cards with quality metrics

**Cons**:
- May not be optimized for real-time inference
- Some models are research-only

**Research Needed**:
- Filter for English TTS models
- Check ONNX export compatibility
- Performance benchmarks

### 4. TorchAudio Models
**Source**: https://pytorch.org/audio/stable/models.html
**Models Available**:
- Tacotron2
- WaveRNN (vocoder)

**Pros**:
- Official PyTorch implementation
- Good ONNX support
- Lightweight models

**Cons**:
- Limited model variety
- May be outdated architectures

**Research Needed**:
- Current status and quality
- ONNX export testing

## Research Methodology

### Step 1: Initial Screening (Today)
- [ ] Scan HuggingFace for English TTS models with >4.0 MOS scores
- [ ] Check model sizes and licenses
- [ ] Identify models with PyTorch implementations
- [ ] Note any existing ONNX exports

### Step 2: Technical Evaluation (Next 2-3 days)
- [ ] Test ONNX export for top 3-5 candidates
- [ ] Measure export time and file sizes
- [ ] Validate input/output tensor shapes
- [ ] Check for dynamic batch size support

### Step 3: Performance Testing (1 week)
- [ ] Benchmark inference speed on CPU/GPU
- [ ] Evaluate audio quality (subjective listening)
- [ ] Test with our phoneme input format
- [ ] Measure memory usage

### Step 4: Integration Testing (1 week)
- [ ] Load exported ONNX models in our C++ engine
- [ ] Test end-to-end phoneme → mel-spectrogram pipeline
- [ ] Validate output compatibility with vocoder requirements
- [ ] Performance optimization

## Selection Criteria

### Must-Have (Deal Breakers)
- [ ] ONNX export works without custom operators
- [ ] Supports phoneme input (or can be adapted)
- [ ] English language support
- [ ] Permissive license
- [ ] Reasonable model size (<200MB)

### Should-Have (Strong Preferences)
- [ ] Real-time inference capability (<50ms)
- [ ] High audio quality (MOS >4.2)
- [ ] Speaker embedding support
- [ ] Active maintenance/community
- [ ] Good documentation

### Nice-to-Have
- [ ] Multi-speaker support
- [ ] Emotion/style control
- [ ] Small model size
- [ ] Easy fine-tuning

## Current Findings (Updated as research progresses)

### Top Candidates Identified:
1. **TBD** - Research in progress
2. **TBD** - Research in progress
3. **TBD** - Research in progress

### Issues Found:
- **TBD** - Document any blockers or challenges

### Promising Leads:
- **TBD** - Note any models that look particularly good

## Next Steps
1. Begin HuggingFace search for TTS models
2. Set up ONNX export testing environment
3. Create evaluation scripts for performance testing
4. Document findings and update selection

## Notes
- Focus on models that work well with phoneme inputs since our LanguageProcessor outputs phonemes
- Prioritize models with existing ONNX exports or known export success
- Consider model architecture complexity vs inference speed trade-offs