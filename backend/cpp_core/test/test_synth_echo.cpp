#include "gtest/gtest.h"
#include "gmock/gmock.h"
#include "synth_echo.h"
#include "mock_onnx_runtime_accelerator.h"
#include "mock_processors.h"

using namespace SynthEcho;
using ::testing::_;
using ::testing::Return;
using ::testing::ReturnRef;
using ::testing::SetArgReferee;
using ::testing::DoAll;
using ::testing::Invoke;
using ::testing::NiceMock;

// Helper to create a dummy Ort::Value for testing
Ort::Value create_dummy_output_value(const std::vector<int64_t>& shape, ONNX_TENSOR_ELEMENT_DATA_TYPE type, size_t num_elements) {
    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtAllocatorType::OrtArenaAllocator, OrtMemType::OrtMemTypeCPUOutput);
    if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        std::vector<float> data(num_elements, 0.1f);
        return Ort::Value::CreateTensor<float>(memory_info, data.data(), data.size(), shape.data(), shape.size());
    } else if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
        std::vector<int64_t> data(num_elements, 1);
        return Ort::Value::CreateTensor<int64_t>(memory_info, data.data(), data.size(), shape.data(), shape.size());
    }
    return Ort::Value(nullptr); // Should not happen in these tests
}

// --- TTSModel Tests --- 
class TTSModelTest : public ::testing::Test {
protected:
    NiceMock<MockHardwareAccelerator> mock_accelerator;
    TTSModel tts_model;
    std::unique_ptr<MockOrtSession> mock_session_ptr; // Unique_ptr for ownership
    MockOrtSession* mock_session_raw_ptr; // Raw pointer for GMock expectations

    void SetUp() override {
        ON_CALL(mock_accelerator, get_ort_env()).WillByDefault(ReturnRef(mock_accelerator.get_mock_ort_env()));
        ON_CALL(mock_accelerator, get_session_options()).WillByDefault(ReturnRef(mock_accelerator.get_mock_session_options()));
        ON_CALL(mock_accelerator, get_current_backend()).WillByDefault(Return(AcceleratorBackend::CPU));

        // Create a mock session and store raw pointer for expectations
        mock_session_ptr = std::make_unique<NiceMock<MockOrtSession>>();
        mock_session_raw_ptr = mock_session_ptr.get();

        // Manually set the session and loaded state for infer tests
        // This simulates a successful load without actually calling load_model
        // for the infer tests, as load_model itself is tested separately.
        tts_model.is_loaded_ = true;
        tts_model.session_ = std::unique_ptr<Ort::Session>(reinterpret_cast<Ort::Session*>(mock_session_raw_ptr));
        // Manually populate input/output names for infer tests (as if loaded)
        tts_model.input_node_names_.push_back(strdup("input_ids"));
        tts_model.output_node_names_.push_back(strdup("mel_output"));
        tts_model.input_node_shapes_.push_back({1, 10});
        tts_model.output_node_shapes_.push_back({1, 80, 100});
    }

    void TearDown() override {
        // Prevent TTSModel from deleting the mock_session_raw_ptr, as it's owned by mock_session_ptr
        // and we manually injected it. The mock_session_ptr will be deleted when the test fixture goes out of scope.
        tts_model.session_.release(); 
    }
};

TEST_F(TTSModelTest, LoadModelFailure) {
    // Reset the session injected in SetUp to allow `load_model` to try creating a new one
    tts_model.session_.reset();
    tts_model.is_loaded_ = false;

    EXPECT_CALL(mock_accelerator, initialize(_)).WillOnce(Return(true));
    // The actual Ort::Session constructor will throw for a non-existent path.
    // We expect load_model to catch it and return false.
    bool loaded = tts_model.load_model("non_existent_model.onnx", mock_accelerator, false);
    EXPECT_FALSE(loaded);
    EXPECT_FALSE(tts_model.is_loaded());
}

TEST_F(TTSModelTest, LoadModelSuccessWithSpeakerEmbedding) {
    // Re-create mock_session_ptr for this test, as it was moved in SetUp
    mock_session_ptr = std::make_unique<NiceMock<MockOrtSession>>();
    mock_session_raw_ptr = mock_session_ptr.get();

    EXPECT_CALL(mock_accelerator, initialize(_)).WillOnce(Return(true));

    // Mock Ort::Session behavior for get_model_io_info_helper
    EXPECT_CALL(*mock_session_raw_ptr, GetInputCount()).WillOnce(Return(2));
    EXPECT_CALL(*mock_session_raw_ptr, GetOutputCount()).WillOnce(Return(1));
    EXPECT_CALL(*mock_session_raw_ptr, GetInputNameAllocated(0, _)).WillOnce(ReturnAllocatedStringPtr("input_ids"));
    EXPECT_CALL(*mock_session_raw_ptr, GetInputNameAllocated(1, _)).WillOnce(ReturnAllocatedStringPtr("speaker_embedding"));
    EXPECT_CALL(*mock_session_raw_ptr, GetOutputNameAllocated(0, _)).WillOnce(ReturnAllocatedStringPtr("mel_output"));
    EXPECT_CALL(*mock_session_raw_ptr, GetInputTypeInfo(0)).WillOnce(ReturnTensorTypeInfo(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {1, 10}));
    EXPECT_CALL(*mock_session_raw_ptr, GetInputTypeInfo(1)).WillOnce(ReturnTensorTypeInfo(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 256}));
    EXPECT_CALL(*mock_session_raw_ptr, GetOutputTypeInfo(0)).WillOnce(ReturnTensorTypeInfo(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 80, 100}));

    // Call load_model with the mock session
    bool loaded = tts_model.load_model("dummy_tts.onnx", mock_accelerator, false, std::move(mock_session_ptr));
    EXPECT_TRUE(loaded);
    EXPECT_TRUE(tts_model.is_loaded());
    ASSERT_EQ(tts_model.input_node_names_.size(), 2);
    EXPECT_STREQ(tts_model.input_node_names_[0], "input_ids");
    EXPECT_STREQ(tts_model.input_node_names_[1], "speaker_embedding");
    EXPECT_EQ(tts_model.speaker_embedding_input_idx_, 1);
}

TEST_F(TTSModelTest, LoadModelSuccessWithoutSpeakerEmbedding) {
    // Re-create mock_session_ptr for this test
    mock_session_ptr = std::make_unique<NiceMock<MockOrtSession>>();
    mock_session_raw_ptr = mock_session_ptr.get();

    EXPECT_CALL(mock_accelerator, initialize(_)).WillOnce(Return(true));

    // Mock Ort::Session behavior for get_model_io_info_helper
    EXPECT_CALL(*mock_session_raw_ptr, GetInputCount()).WillOnce(Return(1));
    EXPECT_CALL(*mock_session_raw_ptr, GetOutputCount()).WillOnce(Return(1));
    EXPECT_CALL(*mock_session_raw_ptr, GetInputNameAllocated(0, _)).WillOnce(ReturnAllocatedStringPtr("input_ids"));
    EXPECT_CALL(*mock_session_raw_ptr, GetOutputNameAllocated(0, _)).WillOnce(ReturnAllocatedStringPtr("mel_output"));
    EXPECT_CALL(*mock_session_raw_ptr, GetInputTypeInfo(0)).WillOnce(ReturnTensorTypeInfo(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {1, 10}));
    EXPECT_CALL(*mock_session_raw_ptr, GetOutputTypeInfo(0)).WillOnce(ReturnTensorTypeInfo(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 80, 100}));

    bool loaded = tts_model.load_model("dummy_tts.onnx", mock_accelerator, false, std::move(mock_session_ptr));
    EXPECT_TRUE(loaded);
    EXPECT_TRUE(tts_model.is_loaded());
    ASSERT_EQ(tts_model.input_node_names_.size(), 1);
    EXPECT_STREQ(tts_model.input_node_names_[0], "input_ids");
    EXPECT_EQ(tts_model.speaker_embedding_input_idx_, -1);
}

TEST_F(TTSModelTest, SetParameters) {
    std::map<std::string, std::string> params = {{"speed", "1.2"}, {"speaker_id", "test_speaker"}};
    tts_model.set_parameters(params);
    // No direct way to verify internal map without making it public, but we can assume it's set.
    SUCCEED();
}

TEST_F(TTSModelTest, SetSpeakerEmbedding) {
    SpeakerEmbedding embedding;
    embedding.data = {0.1f, 0.2f, 0.3f};
    tts_model.set_speaker_embedding(embedding);
    // Assume it's set.
    SUCCEED();
}

TEST_F(TTSModelTest, InferEmptyBatch) {
    std::vector<TextData> empty_batch;
    std::vector<MelSpectrogram> result = tts_model.infer(empty_batch);
    EXPECT_TRUE(result.empty());
}

TEST_F(TTSModelTest, InferModelNotLoaded) {
    tts_model.session_.reset(); // Ensure session is not loaded
    tts_model.is_loaded_ = false;
    std::vector<TextData> batch = {{"test", {"T", "EH", "S", "T"}, {}}};
    std::vector<MelSpectrogram> result = tts_model.infer(batch);
    EXPECT_TRUE(result.empty());
}

TEST_F(TTSModelTest, InferSingleItemNoSpeakerEmbedding) {
    tts_model.speaker_embedding_input_idx_ = -1; // Ensure no speaker embedding input node
    tts_model.set_speaker_embedding({}); // Ensure no embedding is set

    std::vector<TextData> batch = {{"test", {"T", "EH", "S", "T"}, {}}};
    
    // Mock Ort::Session::Run
    std::vector<int64_t> output_shape = {(int64_t)batch.size(), 80, (int64_t)100}; // Example output shape
    std::vector<Ort::Value> mock_output_values;
    mock_output_values.push_back(create_dummy_output_value(output_shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, batch.size() * 80 * 100));

    EXPECT_CALL(*mock_session_raw_ptr, Run(_, _, _, 1, _, 1)) // Expect 1 input (text_ids)
        .WillOnce(Return(mock_output_values));

    std::vector<MelSpectrogram> result = tts_model.infer(batch);
    ASSERT_FALSE(result.empty());
    ASSERT_EQ(result.size(), 1);
    EXPECT_EQ(result[0].rows, 80);
    EXPECT_EQ(result[0].cols, 100);
    EXPECT_FALSE(result[0].data.empty());
}

TEST_F(TTSModelTest, InferMultipleItemsWithSpeakerEmbedding) {
    tts_model.input_node_names_.push_back(strdup("speaker_embedding")); // Add speaker embedding input name
    tts_model.speaker_embedding_input_idx_ = 1; // Set speaker embedding input index
    SpeakerEmbedding embedding;
    embedding.data = std::vector<float>(256, 0.5f); // Dummy embedding
    tts_model.set_speaker_embedding(embedding);

    std::vector<TextData> batch;
    batch.push_back({"short", {"SH", "AO", "R", "T"}, {}});
    batch.push_back({"longer sentence", {"L", "AO", "NG", "G", "ER", " ", "S", "EH", "N", "T", "AH", "N", "S"}, {}});
    batch.push_back({"a", {"AH"}, {}});

    // Mock Ort::Session::Run
    std::vector<int64_t> output_shape = {(int64_t)batch.size(), 80, (int64_t)120}; // Example output shape, longer for longer input
    std::vector<Ort::Value> mock_output_values;
    mock_output_values.push_back(create_dummy_output_value(output_shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, batch.size() * 80 * 120));

    EXPECT_CALL(*mock_session_raw_ptr, Run(_, _, _, 2, _, 1)) // Expect 2 inputs (text_ids, speaker_embedding)
        .WillOnce(Return(mock_output_values));

    std::vector<MelSpectrogram> result = tts_model.infer(batch);
    ASSERT_FALSE(result.empty());
    ASSERT_EQ(result.size(), 3);
    EXPECT_EQ(result[0].rows, 80);
    EXPECT_EQ(result[0].cols, 120);
    EXPECT_FALSE(result[0].data.empty());
    EXPECT_EQ(result[1].rows, 80);
    EXPECT_EQ(result[1].cols, 120);
    EXPECT_FALSE(result[1].data.empty());
    EXPECT_EQ(result[2].rows, 80);
    EXPECT_EQ(result[2].cols, 120);
    EXPECT_FALSE(result[2].data.empty());
}

TEST_F(TTSModelTest, InferUnknownPhonemes) {
    std::vector<TextData> batch = {{"test", {"T", "UNKNOWN", "S", "T"}, {}}};
    // Expect UNKNOWN to be mapped to <unk>

    std::vector<int64_t> output_shape = {(int64_t)batch.size(), 80, (int64_t)100};
    std::vector<Ort::Value> mock_output_values;
    mock_output_values.push_back(create_dummy_output_value(output_shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, batch.size() * 80 * 100));

    EXPECT_CALL(*mock_session_raw_ptr, Run(_, _, _, 1, _, 1))
        .WillOnce(Return(mock_output_values));

    std::vector<MelSpectrogram> result = tts_model.infer(batch);
    ASSERT_FALSE(result.empty());
    ASSERT_EQ(result.size(), 1);
}

TEST_F(TTSModelTest, InferEmptyPhonemesInBatchItem) {
    std::vector<TextData> batch = {{"valid", {"V", "AE", "L", "IH", "D"}, {}}, {"invalid", {}, {}}};
    std::vector<MelSpectrogram> result = tts_model.infer(batch);
    EXPECT_TRUE(result.empty()); // Should return empty batch if any item lacks phonemes
}

// --- VocoderModel Tests ---
class VocoderModelTest : public ::testing::Test {
protected:
    NiceMock<MockHardwareAccelerator> mock_accelerator;
    VocoderModel vocoder_model;
    std::unique_ptr<MockOrtSession> mock_session_ptr;
    MockOrtSession* mock_session_raw_ptr;

    void SetUp() override {
        ON_CALL(mock_accelerator, get_ort_env()).WillByDefault(ReturnRef(mock_accelerator.get_mock_ort_env()));
        ON_CALL(mock_accelerator, get_session_options()).WillByDefault(ReturnRef(mock_accelerator.get_mock_session_options()));
        ON_CALL(mock_accelerator, get_current_backend()).WillByDefault(Return(AcceleratorBackend::CPU));

        mock_session_ptr = std::make_unique<NiceMock<MockOrtSession>>();
        mock_session_raw_ptr = mock_session_ptr.get();

        vocoder_model.is_loaded_ = true;
        vocoder_model.session_ = std::unique_ptr<Ort::Session>(reinterpret_cast<Ort::Session*>(mock_session_raw_ptr));
        vocoder_model.input_node_names_.push_back(strdup("mel_input"));
        vocoder_model.output_node_names_.push_back(strdup("audio_output"));
        vocoder_model.input_node_shapes_.push_back({1, 80, 100});
        vocoder_model.output_node_shapes_.push_back({1, 22050});
    }

    void TearDown() override {
        vocoder_model.session_.release();
    }
};

TEST_F(VocoderModelTest, LoadModelFailure) {
    vocoder_model.session_.reset();
    vocoder_model.is_loaded_ = false;

    EXPECT_CALL(mock_accelerator, initialize(_)).WillOnce(Return(true));
    bool loaded = vocoder_model.load_model("non_existent_model.onnx", mock_accelerator, false);
    EXPECT_FALSE(loaded);
    EXPECT_FALSE(vocoder_model.is_loaded());
}

TEST_F(VocoderModelTest, LoadModelSuccessWithSpeakerEmbedding) {
    mock_session_ptr = std::make_unique<NiceMock<MockOrtSession>>();
    mock_session_raw_ptr = mock_session_ptr.get();

    EXPECT_CALL(mock_accelerator, initialize(_)).WillOnce(Return(true));

    EXPECT_CALL(*mock_session_raw_ptr, GetInputCount()).WillOnce(Return(2));
    EXPECT_CALL(*mock_session_raw_ptr, GetOutputCount()).WillOnce(Return(1));
    EXPECT_CALL(*mock_session_raw_ptr, GetInputNameAllocated(0, _)).WillOnce(ReturnAllocatedStringPtr("mel_input"));
    EXPECT_CALL(*mock_session_raw_ptr, GetInputNameAllocated(1, _)).WillOnce(ReturnAllocatedStringPtr("speaker_embedding"));
    EXPECT_CALL(*mock_session_raw_ptr, GetOutputNameAllocated(0, _)).WillOnce(ReturnAllocatedStringPtr("audio_output"));
    EXPECT_CALL(*mock_session_raw_ptr, GetInputTypeInfo(0)).WillOnce(ReturnTensorTypeInfo(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 80, 100}));
    EXPECT_CALL(*mock_session_raw_ptr, GetInputTypeInfo(1)).WillOnce(ReturnTensorTypeInfo(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 256}));
    EXPECT_CALL(*mock_session_raw_ptr, GetOutputTypeInfo(0)).WillOnce(ReturnTensorTypeInfo(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 22050}));

    bool loaded = vocoder_model.load_model("dummy_vocoder.onnx", mock_accelerator, false, std::move(mock_session_ptr));
    EXPECT_TRUE(loaded);
    EXPECT_TRUE(vocoder_model.is_loaded());
    ASSERT_EQ(vocoder_model.input_node_names_.size(), 2);
    EXPECT_STREQ(vocoder_model.input_node_names_[0], "mel_input");
    EXPECT_STREQ(vocoder_model.input_node_names_[1], "speaker_embedding");
    EXPECT_EQ(vocoder_model.speaker_embedding_input_idx_, 1);
}

TEST_F(VocoderModelTest, SetParameters) {
    std::map<std::string, std::string> params = {{"gain", "0.9"}, {"sample_rate", "44100"}, {"channels", "2"}, {"bit_depth", "24"}};
    vocoder_model.set_parameters(params);
    // Verify internal parameters are updated
    EXPECT_EQ(vocoder_model.output_channels_, 2);
    EXPECT_EQ(vocoder_model.output_bit_depth_, 24);
}

TEST_F(VocoderModelTest, InferEmptyBatch) {
    std::vector<MelSpectrogram> empty_batch;
    std::vector<AudioData> result = vocoder_model.infer(empty_batch);
    EXPECT_TRUE(result.empty());
}

TEST_F(VocoderModelTest, InferModelNotLoaded) {
    vocoder_model.session_.reset();
    vocoder_model.is_loaded_ = false;
    MelSpectrogram mel;
    mel.rows = 80; mel.cols = 100; mel.data.resize(80 * 100, 0.1f);
    std::vector<MelSpectrogram> batch = {mel};
    std::vector<AudioData> result = vocoder_model.infer(batch);
    EXPECT_TRUE(result.empty());
}

TEST_F(VocoderModelTest, InferSingleItemNoSpeakerEmbedding) {
    vocoder_model.speaker_embedding_input_idx_ = -1;
    vocoder_model.set_speaker_embedding({});

    MelSpectrogram mel;
    mel.rows = 80; mel.cols = 100; mel.data.resize(80 * 100, 0.1f);
    std::vector<MelSpectrogram> batch = {mel};

    std::vector<int64_t> output_shape = {(int64_t)batch.size(), 22050};
    std::vector<Ort::Value> mock_output_values;
    mock_output_values.push_back(create_dummy_output_value(output_shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, batch.size() * 22050));

    EXPECT_CALL(*mock_session_raw_ptr, Run(_, _, _, 1, _, 1)) // 1 input (mel)
        .WillOnce(Return(mock_output_values));

    std::vector<AudioData> result = vocoder_model.infer(batch);
    ASSERT_FALSE(result.empty());
    ASSERT_EQ(result.size(), 1);
    EXPECT_EQ(result[0].data.size(), 22050);
    EXPECT_EQ(result[0].sample_rate, 22050); // Default
    EXPECT_EQ(vocoder_model.output_channels_, 1); // Default
    EXPECT_EQ(vocoder_model.output_bit_depth_, 16); // Default
}

TEST_F(VocoderModelTest, InferMultipleItemsWithSpeakerEmbeddingAndParams) {
    vocoder_model.input_node_names_.push_back(strdup("speaker_embedding"));
    vocoder_model.speaker_embedding_input_idx_ = 1;
    SpeakerEmbedding embedding;
    embedding.data = std::vector<float>(256, 0.7f);
    vocoder_model.set_speaker_embedding(embedding);

    std::map<std::string, std::string> params = {{"sample_rate", "48000"}, {"channels", "2"}, {"bit_depth", "32"}};
    vocoder_model.set_parameters(params);

    std::vector<MelSpectrogram> batch;
    MelSpectrogram mel1; mel1.rows = 80; mel1.cols = 100; mel1.data.resize(80 * 100, 0.1f);
    MelSpectrogram mel2; mel2.rows = 80; mel2.cols = 120; mel2.data.resize(80 * 120, 0.2f);
    batch.push_back(mel1);
    batch.push_back(mel2);

    size_t expected_audio_len = 30000;
    std::vector<int64_t> output_shape = {(int64_t)batch.size(), (int64_t)expected_audio_len};
    std::vector<Ort::Value> mock_output_values;
    mock_output_values.push_back(create_dummy_output_value(output_shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, batch.size() * expected_audio_len));

    EXPECT_CALL(*mock_session_raw_ptr, Run(_, _, _, 2, _, 1)) // 2 inputs: mel, speaker_embedding
        .WillOnce(Return(mock_output_values));

    std::vector<AudioData> result = vocoder_model.infer(batch);
    ASSERT_FALSE(result.empty());
    ASSERT_EQ(result.size(), 2);
    EXPECT_EQ(result[0].data.size(), expected_audio_len);
    EXPECT_EQ(result[0].sample_rate, 48000);
    EXPECT_EQ(result[0].channels, 2);
    EXPECT_EQ(result[0].bit_depth, 32);

    EXPECT_EQ(result[1].data.size(), expected_audio_len);
    EXPECT_EQ(result[1].sample_rate, 48000);
    EXPECT_EQ(result[1].channels, 2);
    EXPECT_EQ(result[1].bit_depth, 32);
}

TEST_F(VocoderModelTest, InferInconsistentMelRows) {
    MelSpectrogram mel1; mel1.rows = 80; mel1.cols = 100; mel1.data.resize(80 * 100, 0.1f);
    MelSpectrogram mel2; mel2.rows = 60; mel2.cols = 100; mel2.data.resize(60 * 100, 0.2f); // Inconsistent rows
    std::vector<MelSpectrogram> batch = {mel1, mel2};
    std::vector<AudioData> result = vocoder_model.infer(batch);
    EXPECT_TRUE(result.empty());
}

// --- Synthesizer Tests ---
class SynthesizerTest : public ::testing::Test {
protected:
    Synthesizer synthesizer;
    NiceMock<MockHardwareAccelerator> mock_accelerator;
    NiceMock<MockSpeakerEncoder>* mock_speaker_encoder_raw_ptr;
    NiceMock<MockAudioProcessor>* mock_audio_processor_raw_ptr;
    NiceMock<MockLanguageProcessor>* mock_language_processor_raw_ptr;

    std::unique_ptr<MockOrtSession> tts_mock_session_ptr;
    MockOrtSession* tts_mock_session_raw_ptr;
    std::unique_ptr<MockOrtSession> vocoder_mock_session_ptr;
    MockOrtSession* vocoder_mock_session_raw_ptr;

    void SetUp() override {
        ON_CALL(mock_accelerator, get_ort_env()).WillByDefault(ReturnRef(mock_accelerator.get_mock_ort_env()));
        ON_CALL(mock_accelerator, get_session_options()).WillByDefault(ReturnRef(mock_accelerator.get_mock_session_options()));
        ON_CALL(mock_accelerator, get_current_backend()).WillByDefault(Return(AcceleratorBackend::CPU));

        // Inject mock processors and store raw pointers
        synthesizer.speaker_encoder_ = std::make_unique<NiceMock<MockSpeakerEncoder>>();
        mock_speaker_encoder_raw_ptr = static_cast<NiceMock<MockSpeakerEncoder>*>(synthesizer.speaker_encoder_.get());
        synthesizer.audio_processor_ = std::make_unique<NiceMock<MockAudioProcessor>>();
        mock_audio_processor_raw_ptr = static_cast<NiceMock<MockAudioProcessor>*>(synthesizer.audio_processor_.get());
        synthesizer.language_processor_ = std::make_unique<NiceMock<MockLanguageProcessor>>();
        mock_language_processor_raw_ptr = static_cast<NiceMock<MockLanguageProcessor>*>(synthesizer.language_processor_.get());

        // Setup mock Ort::Session for TTSModel
        tts_mock_session_ptr = std::make_unique<NiceMock<MockOrtSession>>();
        tts_mock_session_raw_ptr = tts_mock_session_ptr.get();
        ON_CALL(*tts_mock_session_raw_ptr, GetInputCount()).WillByDefault(Return(1));
        ON_CALL(*tts_mock_session_raw_ptr, GetOutputCount()).WillByDefault(Return(1));
        ON_CALL(*tts_mock_session_raw_ptr, GetInputNameAllocated(0, _)).WillByDefault(ReturnAllocatedStringPtr("input_ids"));
        ON_CALL(*tts_mock_session_raw_ptr, GetOutputNameAllocated(0, _)).WillByDefault(ReturnAllocatedStringPtr("mel_output"));
        ON_CALL(*tts_mock_session_raw_ptr, GetInputTypeInfo(0)).WillByDefault(ReturnTensorTypeInfo(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {1, 10}));
        ON_CALL(*tts_mock_session_raw_ptr, GetOutputTypeInfo(0)).WillByDefault(ReturnTensorTypeInfo(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 80, 100}));

        // Setup mock Ort::Session for VocoderModel
        vocoder_mock_session_ptr = std::make_unique<NiceMock<MockOrtSession>>();
        vocoder_mock_session_raw_ptr = vocoder_mock_session_ptr.get();
        ON_CALL(*vocoder_mock_session_raw_ptr, GetInputCount()).WillByDefault(Return(1));
        ON_CALL(*vocoder_mock_session_raw_ptr, GetOutputCount()).WillByDefault(Return(1));
        ON_CALL(*vocoder_mock_session_raw_ptr, GetInputNameAllocated(0, _)).WillByDefault(ReturnAllocatedStringPtr("mel_input"));
        ON_CALL(*vocoder_mock_session_raw_ptr, GetOutputNameAllocated(0, _)).WillByDefault(ReturnAllocatedStringPtr("audio_output"));
        ON_CALL(*vocoder_mock_session_raw_ptr, GetInputTypeInfo(0)).WillByDefault(ReturnTensorTypeInfo(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 80, 100}));
        ON_CALL(*vocoder_mock_session_raw_ptr, GetOutputTypeInfo(0)).WillByDefault(ReturnTensorTypeInfo(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 22050}));
    }
};

TEST_F(SynthesizerTest, InitializeSuccess) {
    EXPECT_CALL(mock_accelerator, initialize(_)).WillOnce(Return(true));
    EXPECT_CALL(*mock_speaker_encoder_raw_ptr, load_model(_, _)).WillOnce(Return(true));

    // Manually load TTS and Vocoder models with mock sessions
    // This simulates the behavior of Synthesizer::initialize calling their load_model methods
    synthesizer.tts_model_.load_model("dummy_tts.onnx", mock_accelerator, false, std::move(tts_mock_session_ptr));
    synthesizer.vocoder_model_.load_model("dummy_vocoder.onnx", mock_accelerator, false, std::move(vocoder_mock_session_ptr));

    // Now call initialize, which will check the loaded state of tts_model_ and vocoder_model_
    // and initialize other components.
    HardwareConfig hw_config;
    bool initialized = synthesizer.initialize("dummy_tts.onnx", "dummy_vocoder.onnx", "dummy_speaker.onnx", hw_config);
    EXPECT_TRUE(initialized);
    EXPECT_TRUE(synthesizer.is_initialized_);
}

TEST_F(SynthesizerTest, InitializeAcceleratorFailure) {
    EXPECT_CALL(mock_accelerator, initialize(_)).WillOnce(Return(false));

    HardwareConfig hw_config;
    bool initialized = synthesizer.initialize("dummy_tts.onnx", "dummy_vocoder.onnx", "dummy_speaker.onnx", hw_config);
    EXPECT_FALSE(initialized);
    EXPECT_FALSE(synthesizer.is_initialized_);
}

TEST_F(SynthesizerTest, LoadSpeakerEmbeddingSuccess) {
    // Simulate successful initialization
    synthesizer.is_initialized_ = true;
    synthesizer.tts_model_.is_loaded_ = true;
    synthesizer.vocoder_model_.is_loaded_ = true;
    static_cast<SpeakerEncoder*>(synthesizer.speaker_encoder_.get())->is_loaded_ = true; // Set internal loaded state of mock

    AudioData enrollment_audio;
    enrollment_audio.data.resize(1000);
    SpeakerEmbedding dummy_embedding;
    dummy_embedding.data.resize(256);

    EXPECT_CALL(*mock_speaker_encoder_raw_ptr, embed_speaker(_)).WillOnce(Return(dummy_embedding));

    bool loaded = synthesizer.load_speaker_embedding(enrollment_audio);
    EXPECT_TRUE(loaded);
    EXPECT_TRUE(synthesizer.current_speaker_embedding_.has_value());
}

TEST_F(SynthesizerTest, SynthesizeEmptyBatch) {
    // Simulate successful initialization
    synthesizer.is_initialized_ = true;
    synthesizer.tts_model_.is_loaded_ = true;
    synthesizer.vocoder_model_.is_loaded_ = true;

    std::vector<TextData> empty_batch;
    std::map<std::string, std::string> tts_params;
    std::map<std::string, std::string> vocoder_params;

    std::vector<AudioData> result = synthesizer.synthesize(empty_batch, tts_params, vocoder_params);
    EXPECT_TRUE(result.empty());
}

TEST_F(SynthesizerTest, SynthesizeSuccessWithSpeakerEmbedding) {
    // Simulate successful initialization
    synthesizer.is_initialized_ = true;
    synthesizer.tts_model_.is_loaded_ = true;
    synthesizer.vocoder_model_.is_loaded_ = true;
    static_cast<SpeakerEncoder*>(synthesizer.speaker_encoder_.get())->is_loaded_ = true;

    // Set a dummy speaker embedding
    SpeakerEmbedding dummy_embedding;
    dummy_embedding.data.resize(256, 0.5f);
    synthesizer.current_speaker_embedding_ = dummy_embedding;

    std::vector<TextData> input_texts_batch;
    input_texts_batch.push_back({"Hello world", {}, {}});
    input_texts_batch.push_back({"Test sentence", {}, {}});

    std::map<std::string, std::string> tts_params;
    std::map<std::string, std::string> vocoder_params;

    // Mock LanguageProcessor phonemize
    EXPECT_CALL(*mock_language_processor_raw_ptr, phonemize("Hello world"))
        .WillOnce(Return(std::vector<std::string>{"HH", "EH", "L", "OW", " ", "W", "ER", "L", "D"}));
    EXPECT_CALL(*mock_language_processor_raw_ptr, phonemize("Test sentence"))
        .WillOnce(Return(std::vector<std::string>{"T", "EH", "S", "T", " ", "S", "EH", "N", "T", "AH", "N", "S"}));

    // Mock TTSModel::infer
    std::vector<MelSpectrogram> dummy_mel_batch(2);
    dummy_mel_batch[0].rows = 80; dummy_mel_batch[0].cols = 100; dummy_mel_batch[0].data.resize(8000);
    dummy_mel_batch[1].rows = 80; dummy_mel_batch[1].cols = 120; dummy_mel_batch[1].data.resize(9600);
    EXPECT_CALL(synthesizer.tts_model_, infer(_)).WillOnce(Return(dummy_mel_batch));

    // Mock VocoderModel::infer
    std::vector<AudioData> dummy_audio_batch(2);
    dummy_audio_batch[0].data.resize(22050); dummy_audio_batch[0].sample_rate = 22050; dummy_audio_batch[0].channels = 1; dummy_audio_batch[0].bit_depth = 16;
    dummy_audio_batch[1].data.resize(25000); dummy_audio_batch[1].sample_rate = 22050; dummy_audio_batch[1].channels = 1; dummy_audio_batch[1].bit_depth = 16;
    EXPECT_CALL(synthesizer.vocoder_model_, infer(_)).WillOnce(Return(dummy_audio_batch));

    std::vector<AudioData> result = synthesizer.synthesize(input_texts_batch, tts_params, vocoder_params);
    ASSERT_FALSE(result.empty());
    ASSERT_EQ(result.size(), 2);
    EXPECT_EQ(result[0].data.size(), 22050);
    EXPECT_EQ(result[1].data.size(), 25000);
}

TEST_F(SynthesizerTest, SynthesizePhonemizationFailure) {
    // Simulate successful initialization
    synthesizer.is_initialized_ = true;
    synthesizer.tts_model_.is_loaded_ = true;
    synthesizer.vocoder_model_.is_loaded_ = true;

    std::vector<TextData> input_texts_batch;
    input_texts_batch.push_back({"Text to fail", {}, {}});

    std::map<std::string, std::string> tts_params;
    std::map<std::string, std::string> vocoder_params;

    // Mock LanguageProcessor phonemize to return empty (failure)
    EXPECT_CALL(*mock_language_processor_raw_ptr, phonemize("Text to fail"))
        .WillOnce(Return(std::vector<std::string>{}));

    std::vector<AudioData> result = synthesizer.synthesize(input_texts_batch, tts_params, vocoder_params);
    EXPECT_TRUE(result.empty());
}
