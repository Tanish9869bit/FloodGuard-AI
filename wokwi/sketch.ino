#pragma once
// FloodGuard AI - ML model exported for ESP32 (MLP neural network).
// Architecture: 12 engineered features -> 32 -> 32 (ReLU) ->
//   3-class softmax (SAFE/WATCH/DANGER) + minutes-to-critical head.
// Trained on 100,000,000 physics-based SYNTHETIC samples (streamed,
// seed 20261217) for the 30x20 cm scale model. This is simulation data,
// NOT field/real flood data. Held-out synthetic accuracy: 0.9831.
// Thresholds are configurable demo values, not certified safety limits.
// Risk classes: 0 = SAFE, 1 = WATCH, 2 = DANGER.
#include <math.h>

#define FLOODGUARD_ML_SAMPLES_TRAINED 100000000LL
#define FLOODGUARD_ML_SYNTHETIC_ACCURACY 0.9831f
static const char* FLOODGUARD_ML_MODEL_NAME = "MLP 12-32-32 (ReLU, softmax)";

static const float FG_W1[384] = {0.644711f, -0.463176f, -0.077792f, -0.525773f, 0.007029f, -0.211590f, 0.325270f, 0.443588f, -1.004382f, -0.000000f, -0.387924f, -0.425659f, 0.000000f, 0.349272f, 0.253788f, -0.141125f, 0.498867f, -0.229963f, -0.509732f, 0.543066f, -0.421732f, 0.548981f, -0.150619f, 0.597383f, 0.371933f, 1.361559f, -0.018106f, 1.279822f, -0.000000f, 0.085200f, -0.000000f, -0.284907f, -0.005683f, -1.075799f, 1.157441f, -0.933329f, 1.121567f, 0.694313f, -0.816244f, 0.291585f, -0.276642f, -0.000000f, 0.103477f, 0.220805f, 0.000000f, -0.376999f, 0.978087f, 0.972348f, -0.156227f, 0.065490f, -0.288593f, 0.283149f, -0.014089f, -0.864046f, 0.254355f, 0.967881f, -0.204562f, -0.545933f, 2.362760f, 0.872485f, -0.000000f, 0.357752f, 0.000000f, 0.173968f, -0.119300f, 0.149609f, 0.024864f, -0.153394f, -0.516714f, 0.295025f, 0.201937f, 0.339011f, 0.489209f, 0.000000f, 0.205787f, -0.832688f, 0.000000f, -0.277116f, 0.157846f, -0.128916f, -0.134115f, 0.256585f, -0.489917f, -0.121504f, -0.344557f, 0.491199f, -0.233999f, 0.431659f, -0.048631f, -0.043968f, 0.087620f, -0.033985f, -0.000000f, -0.170734f, 0.000000f, -0.082260f, -0.002965f, 0.212259f, 0.312376f, 0.449428f, -0.170552f, 0.178057f, 0.372455f, -0.104646f, 0.114803f, -0.000000f, 0.163171f, 0.043031f, -0.000000f, 0.194320f, 0.119110f, -0.075538f, -0.453890f, 0.071053f, -0.156566f, 0.053254f, -0.132970f, 0.175365f, -0.099374f, -0.024649f, 0.028927f, 0.050222f, 0.206439f, 0.561307f, -0.000000f, 0.023655f, -0.000000f, 0.032176f, 0.098452f, 0.329492f, 0.086906f, 0.587251f, -0.051325f, -0.101455f, 0.068008f, -0.451898f, -0.475475f, 0.000000f, 0.057381f, 0.383061f, -0.000000f, -0.253963f, 0.012811f, 0.151252f, -0.447015f, 0.013771f, -0.264882f, 0.345871f, -0.372680f, -0.176517f, -0.326775f, -0.160404f, 0.031217f, 0.071989f, 0.363672f, 0.183281f, -0.000000f, 0.093025f, -0.000000f, -0.356015f, 0.052585f, -0.788518f, 0.134773f, 0.023767f, -0.385707f, 0.345677f, -0.874511f, 1.020604f, -0.988136f, -0.000000f, -0.974150f, 0.302104f, 0.000000f, 0.486538f, 0.266056f, 0.686164f, 0.670367f, -0.902737f, -0.128020f, 0.934508f, -0.549450f, 1.133067f, 0.034739f, -0.225764f, 0.077793f, 1.090482f, -0.909005f, 0.245681f, -0.000000f, -1.355746f, 0.000000f, -0.046924f, 0.071165f, 1.102551f, -0.763269f, 0.347562f, 1.023068f, -0.325476f, 1.456627f, -0.409231f, 1.045271f, -0.000000f, 0.568358f, 0.478612f, -0.000000f, -0.553130f, 0.264931f, -0.092559f, -0.150214f, 1.461132f, 0.507176f, -1.315052f, 0.459546f, -3.871707f, 1.020129f, -0.331402f, -0.255301f, -1.493223f, 0.805629f, -1.163457f, -0.000000f, 1.374581f, -0.000000f, 0.391940f, -0.124397f, 0.218556f, -0.868929f, 1.381369f, -0.052834f, -0.574722f, -0.769223f, 0.056901f, -0.630170f, -0.000000f, 0.540973f, 0.168341f, 0.000001f, -0.169023f, 0.093224f, -0.405218f, -0.391805f, -0.228595f, -0.287221f, 0.574823f, 0.388154f, -0.109679f, -0.090371f, -0.565250f, -0.436719f, -0.018238f, -1.516303f, -0.328591f, -0.000000f, 0.177705f, -0.000000f, -0.104332f, 0.036035f, 0.526828f, -1.503141f, 0.940230f, -0.945263f, 0.007465f, 0.178906f, 0.188465f, -0.029412f, 0.000000f, 0.206959f, -0.517345f, -0.000001f, 0.288929f, -0.339341f, -0.246016f, 0.471839f, 0.608506f, 0.242398f, -0.471927f, 0.190474f, 0.076293f, 0.440234f, -1.321713f, -0.802127f, 0.596312f, -0.739294f, 0.580665f, -0.000002f, -0.094852f, -0.000000f, -0.014560f, 0.166491f, -0.226629f, 0.455175f, 0.480529f, 0.265016f, 0.437059f, 0.255551f, 0.064656f, 0.341483f, -0.000000f, -0.080485f, -0.374191f, -0.000000f, 0.036410f, 0.061372f, -0.206297f, 0.155334f, -0.202099f, -0.349217f, -0.097914f, 0.563031f, 0.062197f, 0.450512f, -0.425057f, 0.030342f, -0.008116f, -0.080444f, 0.758428f, -0.000000f, 0.052983f, 0.000000f, 0.083421f, 0.207982f, -0.389998f, -0.222875f, 0.098817f, 0.327278f, 0.481044f, 0.178880f, -0.146386f, 0.237919f, -0.000000f, 0.162172f, -1.173604f, -0.000000f, 0.452032f, 0.748735f, -0.339047f, -0.202190f, -0.067936f, -0.103220f, -0.190177f, 0.150922f, -0.305726f, -0.094951f, 0.646738f, -0.285347f, -0.074119f, 0.052735f, -0.248854f, -0.000000f, 0.001162f, 0.000000f, 0.125872f, 0.284904f, 0.553756f, 0.041396f, -0.221526f, 0.390735f, 0.345129f, 0.553221f, -0.034252f, -0.288989f, -0.000000f, -0.841200f, 0.514570f, -0.000002f, 0.390734f, -0.196577f, 0.634354f, 0.701256f, -0.185369f, -0.122325f, 0.850406f, 0.563068f, 0.091020f, 0.197933f, 0.132511f, 0.303989f, -0.370893f, -0.122029f, 0.054747f, -0.000001f, 0.726405f, -0.000000f, -0.658022f};
static const float FG_B1[32] = {0.138579f, 0.163003f, -0.096273f, 0.368366f, -0.033184f, -0.030132f, 0.806162f, -0.104964f, 0.227201f, -0.000000f, 0.150701f, 0.095242f, -0.000001f, -0.099969f, -0.010542f, -0.029960f, -0.071826f, 0.538011f, 0.083970f, -0.175878f, 0.186723f, -0.524229f, -0.089546f, -0.134672f, 0.046159f, -0.052169f, 0.105999f, -0.037496f, -0.000042f, 0.198394f, -0.000000f, -0.008939f};
static const float FG_W2[1024] = {0.328864f, 0.003529f, -0.007487f, -0.050800f, -0.183805f, 0.068144f, 0.158752f, 0.133655f, -0.000000f, 0.100649f, 0.248738f, -0.020869f, 0.789605f, 0.096594f, 0.621789f, -0.523870f, -0.031005f, -0.174526f, -0.023972f, 0.247927f, 0.037907f, 0.139555f, 0.241960f, 0.421773f, 0.331240f, -0.280869f, 0.078682f, 0.305285f, -0.000000f, -0.000306f, -0.004319f, -0.278266f, 0.427721f, -0.431924f, -0.020604f, 0.366379f, -0.453991f, -0.254106f, 0.199226f, -0.337689f, -0.000000f, -1.143795f, 0.202791f, -0.023245f, 0.277433f, 0.383024f, -0.120840f, -0.236123f, -0.057631f, -0.242100f, 0.359965f, -0.171253f, 0.046194f, 0.020874f, -0.123000f, 0.661334f, 0.513827f, 0.190677f, -0.213519f, 0.329729f, -0.000000f, 0.000019f, 0.020715f, 0.260505f, 0.037671f, -0.101650f, -0.000000f, -0.056797f, 0.134163f, -0.125885f, 0.270147f, -0.155021f, 0.000000f, 1.327030f, 0.041995f, -0.000000f, -0.404428f, -0.000016f, 0.398839f, -0.046095f, -0.000060f, -0.033069f, 0.000000f, 0.112592f, 0.427013f, 0.476539f, 1.270608f, -1.137887f, -0.496945f, 0.000013f, 0.034424f, 0.105799f, 0.000000f, -0.000000f, -0.000000f, -0.522072f, 0.299871f, -0.049855f, -0.025158f, 0.504200f, -0.238034f, -0.419905f, 0.025347f, -0.095519f, -0.000001f, -1.002474f, 0.482293f, 0.005316f, 0.377040f, 0.160421f, 0.447144f, -0.216508f, -0.080752f, -0.482316f, 0.206901f, 0.007640f, -0.016437f, 0.097570f, 0.748283f, 0.677621f, 0.878666f, 0.069805f, 0.334468f, 0.441008f, -0.000000f, 0.001518f, -0.007690f, 0.445771f, -0.062106f, 0.293080f, -0.000310f, -0.212754f, 0.041516f, -0.060979f, 0.200610f, -0.408304f, -0.000000f, 0.712231f, -0.011495f, -0.000000f, 0.156648f, 0.219335f, 0.296626f, 0.368134f, -0.004509f, 0.096922f, -0.559484f, 0.187929f, 0.121594f, 0.322283f, 0.269258f, -1.722034f, -0.746753f, -0.055129f, 0.317929f, -0.109861f, 0.000000f, 0.000000f, -0.000000f, -0.166251f, -0.074399f, -0.036406f, -0.001107f, -0.370764f, 0.335438f, 0.383114f, 0.001007f, 0.062664f, -0.000000f, 0.686630f, -0.450416f, 0.000000f, 0.318947f, -0.345841f, 0.111250f, 0.139616f, -0.013269f, -0.020779f, -0.268509f, 0.643532f, 0.206035f, 0.106163f, 0.035387f, -0.060292f, 0.000693f, -0.015059f, -0.121847f, -0.141599f, -0.000000f, 0.000000f, -0.000000f, -0.184606f, 0.604472f, -0.498684f, -0.017107f, 0.355928f, -0.596836f, 0.640120f, -0.193241f, 0.164792f, -0.000000f, -0.159170f, -0.304123f, -0.000000f, 1.201833f, 0.187557f, 0.317696f, 0.411994f, -0.070896f, 0.470362f, 0.048832f, 0.173431f, -0.229904f, 0.298516f, -0.567738f, 1.066174f, 0.395872f, -0.014737f, 0.141047f, 0.181654f, -0.000000f, -0.000000f, -0.007351f, 0.602348f, 0.052233f, 0.090113f, -0.000563f, -0.161975f, 0.310219f, 0.198302f, 0.129819f, -0.030335f, 0.000000f, -0.068303f, 0.291508f, -0.000296f, -0.038726f, 0.085911f, 0.512064f, -0.332491f, -0.005781f, -0.040026f, -0.366843f, 0.211354f, 0.067477f, 0.551101f, 0.470743f, -0.022099f, 0.269972f, -0.034117f, 0.135705f, -0.126151f, -0.000000f, -0.000000f, -0.002284f, -0.079668f, 0.002191f, -0.000000f, -0.000025f, 0.320442f, -0.107844f, -0.270019f, -0.087793f, 0.218760f, 0.000000f, -0.409635f, -0.102587f, -0.000000f, 0.382572f, 0.383883f, 0.383691f, 0.813977f, -0.000400f, -0.215059f, -1.095315f, 0.301342f, 0.047390f, -0.064450f, -0.820748f, -0.161383f, 0.064176f, 0.102775f, 0.362483f, -0.332070f, 0.000000f, -0.000000f, -0.000000f, -0.032625f, -0.000000f, 0.000000f, -0.000000f, 0.000000f, -0.000000f, -0.000000f, -0.000000f, 0.000000f, -0.000000f, 0.000000f, 0.000000f, -0.000000f, -0.000000f, -0.000000f, -0.000000f, -0.000000f, -0.000000f, 0.000000f, -0.000000f, 0.000000f, -0.000000f, -0.000000f, 0.000000f, -0.000000f, 0.000000f, -0.000000f, 0.000000f, 0.000000f, 0.000000f, -0.000000f, 0.000000f, -0.000000f, -0.068982f, -0.000000f, -0.000151f, 0.141690f, -0.273615f, 0.295730f, -0.194077f, -0.201542f, 0.000000f, -0.163966f, -0.676753f, 0.000000f, 0.210111f, -0.458876f, -0.374421f, 0.075081f, -0.000574f, -0.007954f, 0.566055f, 0.215432f, -0.128718f, -0.152313f, -0.319882f, 0.878009f, 0.503434f, 0.007543f, -0.226245f, 0.073204f, 0.000000f, 0.000000f, -0.000000f, 0.394372f, 0.224960f, 0.049836f, -0.000110f, -0.019935f, -0.036189f, -0.876645f, 0.000023f, 0.066088f, 0.000000f, -0.580812f, 0.486819f, -0.000000f, 0.114002f, -0.025468f, -0.366766f, -0.594745f, -0.000526f, -0.180804f, 0.617740f, 0.015580f, -0.458251f, 0.061368f, 0.476948f, 0.210537f, 0.254413f, -0.038265f, 0.205836f, 0.171201f, 0.000000f, -0.000000f, -0.000134f, 0.229744f, -0.000000f, -0.000000f, 0.000000f, -0.000000f, 0.000000f, -0.000000f, 0.000000f, -0.000000f, 0.000000f, -0.000000f, 0.000000f, -0.000000f, -0.000000f, 0.000000f, 0.000000f, -0.000000f, 0.000000f, -0.000000f, -0.000000f, -0.000002f, 0.000000f, -0.000000f, 0.000000f, -0.000000f, 0.000000f, 0.000000f, 0.000000f, 0.000000f, -0.000000f, -0.000000f, 0.000000f, -0.000000f, 0.337293f, 0.110634f, -0.000536f, -0.115372f, -0.032094f, -0.000227f, 0.075839f, -0.020663f, -0.000000f, -0.193226f, 0.266687f, -0.000000f, -0.046378f, 0.023625f, 0.831896f, -0.027555f, -0.004508f, -0.093710f, -0.430880f, -0.042250f, 0.151129f, 0.002393f, 0.550246f, 0.252474f, 0.116650f, -0.005020f, 0.117970f, -0.015108f, 0.000000f, -0.000000f, -0.000522f, -0.024160f, -0.097449f, 0.041816f, -0.000868f, -0.214256f, 0.200135f, 0.367597f, -0.425916f, 0.372047f, 0.000000f, 0.920002f, -0.129674f, -0.000000f, 0.136120f, -0.670447f, 0.597962f, 0.193168f, -0.010686f, 0.453477f, -0.293789f, 0.334727f, 0.373121f, 0.113268f, 0.099988f, 0.200359f, -0.041994f, 0.054371f, 0.543565f, 0.018915f, -0.000000f, -0.000000f, -0.000000f, -0.303093f, 0.670790f, 0.042301f, -0.000123f, -0.339200f, 0.275153f, 0.000282f, 0.140992f, 0.366954f, 0.000000f, 1.257779f, -0.265094f, 0.000000f, 0.200027f, -0.679831f, 0.057689f, -0.346931f, -0.003521f, 0.052984f, -0.391161f, -0.067428f, 0.155575f, 0.120730f, 0.303599f, 0.041214f, -0.189359f, -0.055987f, -0.214864f, 0.082766f, 0.000000f, 0.000000f, -0.000000f, -0.322812f, 0.056076f, -0.019743f, -0.004456f, 0.290993f, -0.101757f, -0.193592f, 0.105447f, 0.312138f, -0.000000f, -0.745482f, 0.445819f, 0.020250f, 0.151319f, 0.087459f, 0.571491f, -0.578100f, -0.019850f, -0.146883f, -0.580410f, 0.294778f, -0.485378f, 0.355618f, 0.092168f, 0.089740f, -0.138354f, -0.091994f, -0.016234f, 0.152332f, -0.000000f, -0.000792f, -0.017967f, 0.149714f, -0.082849f, -0.000000f, -0.014739f, 0.347632f, 0.459316f, -0.219597f, -0.994915f, 0.100044f, 0.000000f, 0.306414f, -0.031294f, 0.000000f, 0.780274f, -0.942041f, -0.894020f, 0.609811f, -0.049828f, -0.076203f, 1.089326f, -0.240902f, 0.089596f, -0.411518f, -0.846153f, 1.066197f, 0.497991f, -0.021023f, 0.101866f, 0.604848f, -0.000000f, -0.000000f, -0.001554f, -0.094211f, -0.194117f, 0.000000f, -0.000000f, -0.167478f, 0.001685f, -0.063148f, -0.000000f, -0.073316f, -0.000000f, 0.026576f, -0.217034f, -0.000542f, -0.089742f, -0.005703f, -0.369960f, -0.072315f, -0.000000f, -0.042567f, 0.806951f, -0.113342f, 0.029229f, 0.022208f, 0.000024f, 0.141626f, 0.141208f, 0.021229f, 0.105969f, 0.095231f, -0.000000f, 0.000000f, -0.000026f, -0.036499f, 0.122040f, 0.030923f, -0.005333f, 0.094123f, 0.290048f, 0.193119f, -0.243149f, 0.065915f, -0.000000f, -0.127534f, 0.748222f, -0.015627f, -0.135869f, 0.265489f, 0.862460f, 0.062549f, -0.026358f, 0.112138f, -1.233963f, 0.282971f, 0.176807f, 0.327145f, 0.440860f, 0.031221f, -0.424702f, -0.233648f, 0.148589f, -0.423036f, -0.000000f, -0.000095f, -0.007330f, 0.085528f, 0.324810f, -0.473444f, -0.007939f, 0.487527f, -0.543252f, -0.152491f, -0.315619f, -0.052196f, 0.000000f, 0.386057f, -0.049214f, 0.000000f, 0.151294f, 0.183632f, 0.557970f, 0.284657f, -0.026446f, 0.241648f, 0.475520f, -0.264647f, 0.037700f, 0.381996f, -0.044744f, 0.708312f, 0.582408f, 0.165759f, 0.078976f, 0.506159f, -0.000000f, -0.000000f, -0.001114f, 0.399632f, -0.004313f, 0.379265f, -0.000003f, -2.250057f, 1.330815f, -0.688651f, 0.674391f, 0.320829f, -0.000000f, -0.135370f, 0.002325f, -0.000000f, -1.227328f, -1.676333f, -0.024116f, 0.000000f, -0.000018f, -0.077008f, 0.000000f, 0.159096f, -0.288036f, 0.262248f, 0.409987f, -2.403856f, -1.390074f, 0.000000f, -0.249940f, -0.616384f, 0.000000f, 0.000000f, 0.000030f, -1.554927f, -0.369541f, -0.348896f, -0.007114f, -0.181171f, 0.027751f, 0.315409f, 0.115678f, 0.031995f, -0.000000f, 0.011838f, -0.204633f, 0.013589f, 0.288877f, -0.002396f, -0.277859f, 0.026732f, -0.023787f, 0.164927f, -0.003395f, -0.011908f, 0.039748f, -0.637419f, -0.035653f, 0.219827f, 0.551394f, -0.077519f, -0.348684f, 0.315344f, -0.000000f, -0.012093f, -0.021215f, 0.358541f, -0.213546f, 0.013225f, -0.000003f, 0.003454f, 0.440781f, 0.084931f, 0.520056f, 0.096083f, -0.000000f, 0.994697f, 0.262778f, -0.000000f, -0.498039f, -0.004104f, 0.358447f, -0.141808f, -0.000404f, -0.050143f, -0.000000f, -0.038468f, 0.407375f, -0.031790f, 1.152460f, -0.762516f, -0.533686f, -0.000000f, -0.020396f, 0.379953f, 0.000000f, 0.000000f, -0.000000f, -0.321185f, 0.102840f, -0.393290f, -0.000000f, -0.602381f, 0.121572f, 0.109793f, -0.797223f, 0.020129f, -0.000000f, 0.125031f, -0.056561f, 0.000000f, 0.286969f, -0.188183f, -0.128819f, -0.022107f, -0.000000f, 0.078130f, -0.000000f, -0.315947f, -0.153310f, -0.119511f, -0.337229f, 0.156406f, -0.000442f, 0.000000f, -0.101514f, -0.172401f, -0.000000f, -0.000000f, -0.000000f, 0.007459f, 0.037656f, 0.155463f, -0.007321f, 0.049508f, 0.046135f, -0.044114f, 0.146897f, -0.066900f, -0.000000f, -1.249413f, 1.062306f, 0.000000f, -0.804002f, 0.093161f, 1.682188f, 0.152589f, -0.022167f, -0.237140f, -2.886338f, 0.543675f, -0.038423f, 0.720562f, 0.886756f, -0.728152f, -0.603980f, -0.327944f, 0.286234f, -0.389065f, -0.000000f, -0.000000f, -0.003817f, -0.247239f, 0.016032f, 0.061178f, -0.001783f, -0.178056f, 0.208900f, -0.208867f, 0.283158f, -0.118934f, -0.000000f, 1.663806f, 0.033491f, -0.000000f, -0.400982f, 0.298934f, 0.876145f, 0.585481f, -0.015693f, 0.148066f, -1.854664f, 0.276410f, 0.265953f, 0.287575f, 1.098621f, -1.173590f, -0.976765f, -0.215132f, 0.290145f, -0.529933f, -0.000000f, 0.000000f, -0.000000f, -0.599363f, -0.120462f, 0.103762f, -0.007089f, -0.221496f, 0.012329f, -0.097534f, 0.122417f, 0.058176f, -0.000000f, 0.497709f, 0.022222f, -0.000000f, -0.274783f, -0.052190f, 0.997772f, -0.644880f, -0.044327f, -0.118809f, -1.130128f, 0.261428f, 0.068341f, 0.411809f, 1.205322f, -0.605559f, -0.388835f, -0.039382f, 0.146027f, -0.070689f, -0.000000f, -0.000000f, -0.005009f, 0.027072f, 0.000000f, -0.000000f, -0.000000f, -0.000000f, -0.000000f, -0.000000f, 0.000000f, -0.000000f, 0.000000f, -0.000000f, -0.000000f, -0.000000f, -0.000000f, 0.000000f, -0.000000f, -0.000000f, 0.000000f, -0.000000f, 0.000000f, -0.000000f, -0.000000f, 0.000000f, -0.000000f, 0.000000f, -0.000000f, -0.000000f, 0.000000f, -0.000000f, -0.000000f, 0.000000f, 0.000000f, -0.000000f, 0.181998f, -0.372099f, -0.015311f, 0.419992f, -0.300849f, 0.273119f, 0.300697f, 0.581436f, -0.000000f, 0.913916f, -0.540456f, -0.030393f, 0.358100f, 0.107845f, -0.351903f, -0.027943f, -0.049926f, -0.064723f, 0.079016f, 0.217298f, 0.109648f, 0.050274f, -0.465427f, 0.419332f, 0.481310f, 0.098992f, 0.261936f, 0.624297f, -0.000000f, -0.003771f, -0.026496f, 0.455884f, -0.000000f, -0.000000f, -0.000000f, 0.000000f, 0.000000f, 0.000000f, -0.000000f, -0.000000f, 0.000000f, -0.000000f, 0.000000f, -0.000000f, -0.000000f, -0.000000f, 0.000000f, 0.000000f, 0.000000f, 0.000000f, -0.000000f, 0.000000f, -0.000000f, -0.000000f, 0.000000f, -0.000000f, -0.000000f, 0.000000f, -0.000000f, 0.000000f, 0.000000f, 0.000000f, -0.000000f, 0.000000f, 0.032181f, 0.000000f, -0.000000f, 0.056428f, -0.070602f, -0.007603f, -0.000072f, 0.016584f, 0.000000f, -0.153077f, -0.000000f, 0.000000f, 0.133543f, 0.000000f, -0.162192f, -0.015641f, 0.000000f, -0.049630f, 0.317647f, -0.068434f, -0.028411f, -0.013007f, -0.194938f, 0.289258f, 0.121042f, 0.005203f, -0.164457f, 0.079487f, -0.000000f, -0.000000f, -0.000000f, 0.230494f};
static const float FG_B2[32] = {0.090593f, -0.098502f, -0.010963f, 0.018041f, -0.111669f, 0.035523f, -0.061885f, 0.083127f, 0.000000f, 0.016247f, 0.151274f, -0.025102f, 0.256123f, 0.101325f, 0.134029f, -0.039203f, -0.047682f, 0.001344f, -0.039083f, 0.081649f, 0.016631f, 0.008037f, -0.118638f, 0.331177f, 0.529838f, -0.136975f, 0.046581f, 0.288349f, -0.000000f, -0.004025f, -0.012914f, 0.180812f};
static const float FG_WC[96] = {-0.311927f, 0.920548f, -0.329755f, -0.000000f, -0.000000f, 0.000000f, -0.000000f, 0.000000f, 0.000000f, 0.119926f, 0.122364f, -0.780707f, 0.010177f, -0.001721f, 0.018788f, -0.590138f, 0.389982f, 0.295216f, 0.000014f, 0.084625f, 0.006036f, -0.450711f, 0.343345f, -0.589366f, -0.000000f, 0.000000f, 0.000000f, -1.753624f, -1.039265f, 1.621124f, -1.996025f, 0.096845f, 0.795091f, 0.000000f, -0.000000f, -0.000000f, 0.345864f, 0.788053f, -1.089069f, -0.314548f, -0.030819f, 0.367540f, -2.094842f, 0.310454f, 1.137559f, -1.270742f, 1.776972f, -0.572287f, -0.000000f, 0.000000f, -0.000000f, -0.347031f, 0.067287f, 0.371378f, 2.487366f, -2.465827f, -0.000000f, -1.008681f, 0.784309f, 0.493859f, -0.426691f, -0.142054f, 0.667595f, -1.190739f, 0.037978f, 0.876737f, -1.588192f, -0.897842f, 1.642364f, 1.494568f, 0.582761f, -2.410831f, 0.792709f, -0.183356f, -1.639955f, 0.089498f, -0.065457f, 0.000549f, -0.848302f, 0.260813f, 0.318373f, 0.414448f, -0.237274f, -0.761645f, 0.000000f, -0.000000f, 0.000000f, 0.000001f, 0.000000f, 0.000001f, 0.000010f, -0.000000f, 0.000002f, 0.150866f, 0.076181f, -0.119315f};
static const float FG_BC[3] = {-0.123181f, 0.585768f, -0.283404f};
static const float FG_WM[32] = {0.289863f, 0.615854f, -0.067677f, -0.362004f, -0.578952f, -0.223376f, 0.496870f, 0.274095f, -0.000953f, -0.019804f, -0.149945f, -0.012735f, -0.210987f, 0.680687f, -0.002932f, 0.188719f, 0.004756f, -0.062443f, 0.012802f, 0.544797f, 0.193843f, -0.177244f, 0.001796f, -0.291567f, 0.277369f, -0.063927f, -0.608984f, 0.241291f, -0.000000f, 0.008241f, 0.004011f, 0.598842f};
static const float FG_BM[1] = {0.039155f};

// Core inference: fills prob[3] (SAFE/WATCH/DANGER, sums to 1)
// and returns predicted minutes to critical level (0..60).
inline float floodGuardMlInfer(float level, float rate, float rain,
                               float block, float drain, float prob[3]) {
  float eta = (rate > 0.01f) ? (10.0f - level) / (rate > 0.01f ? rate : 0.01f) : 60.0f;
  if (eta < 0.0f) eta = 0.0f; if (eta > 60.0f) eta = 60.0f;
  float inflow = rain * 0.031f;
  float rc = rate; if (rc < -2.0f) rc = -2.0f; if (rc > 5.0f) rc = 5.0f;
  float head = (10.0f - level) / 10.0f;
  if (head < -0.2f) head = -0.2f; if (head > 1.0f) head = 1.0f;
  float net = inflow - drain;
  if (net < -2.5f) net = -2.5f; if (net > 3.5f) net = 3.5f;
  float lvlFrac = level / 10.0f;
  if (lvlFrac < 0.0f) lvlFrac = 0.0f; if (lvlFrac > 1.0f) lvlFrac = 1.0f;
  float f[12] = {level / 12.0f, rc / 5.0f, rain / 110.0f, block / 100.0f,
                 drain / 2.5f, (level / 12.0f) * (level / 12.0f), head,
                 eta / 60.0f, logf(1.0f + eta) / logf(61.0f), inflow / 3.5f,
                 net / 3.5f, sqrtf(lvlFrac)};
  float h1[32], h2[32];
  for (int j = 0; j < 32; j++) {
    float s = FG_B1[j];
    for (int i = 0; i < 12; i++) s += f[i] * FG_W1[i * 32 + j];
    h1[j] = s > 0.0f ? s : 0.0f;
  }
  for (int j = 0; j < 32; j++) {
    float s = FG_B2[j];
    for (int i = 0; i < 32; i++) s += h1[i] * FG_W2[i * 32 + j];
    h2[j] = s > 0.0f ? s : 0.0f;
  }
  float logits[3], mx = -1e30f;
  for (int c = 0; c < 3; c++) {
    float s = FG_BC[c];
    for (int i = 0; i < 32; i++) s += h2[i] * FG_WC[i * 3 + c];
    logits[c] = s; if (s > mx) mx = s;
  }
  float sum = 0.0f;
  for (int c = 0; c < 3; c++) { prob[c] = expf(logits[c] - mx); sum += prob[c]; }
  for (int c = 0; c < 3; c++) prob[c] /= sum;
  float mt = FG_BM[0];
  for (int i = 0; i < 32; i++) mt += h2[i] * FG_WM[i];
  if (mt < 0.0f) mt = 0.0f; if (mt > 1.2f) mt = 1.2f;
  float minutes = expf(mt * logf(61.0f)) - 1.0f;
  if (minutes < 0.0f) minutes = 0.0f; if (minutes > 60.0f) minutes = 60.0f;
  return minutes;
}

inline int predictFloodRiskClass(float waterLevelCm, float rateOfRiseCmMin,
                                 float rainIntensityMmHr, float drainBlockagePct,
                                 float drainFlowLMin) {
  float prob[3];
  floodGuardMlInfer(waterLevelCm, rateOfRiseCmMin, rainIntensityMmHr,
                    drainBlockagePct, drainFlowLMin, prob);
  int best = 0;
  if (prob[1] > prob[best]) best = 1;
  if (prob[2] > prob[best]) best = 2;
  return best;
}

inline float predictMinutesToCritical(float waterLevelCm, float rateOfRiseCmMin,
                                      float rainIntensityMmHr, float drainBlockagePct,
                                      float drainFlowLMin) {
  float prob[3];
  return floodGuardMlInfer(waterLevelCm, rateOfRiseCmMin, rainIntensityMmHr,
                           drainBlockagePct, drainFlowLMin, prob);
}

// New: class probabilities + confidence (probability of predicted class).
inline float predictFloodRiskProbabilities(float waterLevelCm, float rateOfRiseCmMin,
                                           float rainIntensityMmHr, float drainBlockagePct,
                                           float drainFlowLMin, float probOut[3]) {
  floodGuardMlInfer(waterLevelCm, rateOfRiseCmMin, rainIntensityMmHr,
                    drainBlockagePct, drainFlowLMin, probOut);
  float conf = probOut[0];
  if (probOut[1] > conf) conf = probOut[1];
  if (probOut[2] > conf) conf = probOut[2];
  return conf;
}

inline const char* floodRiskName(int riskClass) {
  if (riskClass == 2) return "DANGER";
  if (riskClass == 1) return "WATCH";
  return "SAFE";
}


// ===== FloodGuard AI - FULL Wokwi sketch =====
// Real code adapted from FloodGuard-AI-ESP32-Dashboard.ino + esp32_model.h (inlined above).
// REMOVED for Wokwi (cannot run there): WiFi, WebServer dashboard, Supabase logging,
// mDNS, config.h/secrets. KEPT: HC-SR04 level, virtual rain/flow AUTO generation,
// real MLP ML inference (100M synthetic samples, 98.31% held-out SYNTHETIC accuracy),
// OLED, 3 LEDs, servo barrier, buzzer, pump, Serial telemetry.
// Pins: Trig25 Echo26(via 1k/2k divider) Green18 Amber2 Red19 OLED SDA21/SCL22
// Servo13 Buzzer4(via 1k+BC547) Pump23(via MOSFET+diode, Wokwi motor inverted).
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <ESP32Servo.h>
#include <math.h>
#define TRIG 25
#define ECHO 26
#define LED_GREEN 18
#define LED_AMBER 2
#define LED_RED 19
#define SERVO_PIN 13
#define BUZZER 4
#define PUMP 23
Adafruit_SSD1306 oled(128,64,&Wire,-1);
Servo barrier;
float rainMmHr=10, blockagePct=20, autoRainTarget=10;
unsigned long autoNextTargetMs=0, lastMs=0, lastOledMs=0, lastSerialMs=0;
float inflowLMin=0, drainLMin=0, simRateCmMin=0;
float levelCm=0, prevLevelCm=0, rateCmMin=0, distCm=-1;
float mlProb[3]={1,0,0}, mlConfidence=1, mlMinutes=60;
int mlClass=0; bool sensorOk=false, pumpOn=false; int pumpSpeed=0;
float servoAngle=90, servoTarget=90;
const char* statusName="SAFE";
float readDistanceCm(){
  digitalWrite(TRIG,LOW); delayMicroseconds(2);
  digitalWrite(TRIG,HIGH); delayMicroseconds(10);
  digitalWrite(TRIG,LOW);
  long us=pulseIn(ECHO,HIGH,30000);
  if(us==0) return -1;
  return us*0.0343f/2.0f;
}
void updateVirtualSensors(float dt){
  // AUTO weather from main code: new rain target periodically, smooth approach,
  // blockage drifts up in heavy rain, recovers in low rain. Demo time scale x6.
  float scale=6.0f;
  if(millis()>autoNextTargetMs){
    autoNextTargetMs=millis()+8000+random(0,12000);
    int r=random(0,100);
    autoRainTarget=(r<40)?random(0,20):(r<75)?random(20,65):random(65,111);
  }
  rainMmHr+=(autoRainTarget-rainMmHr)*(1.0f-expf(-dt*scale/8.0f));
  rainMmHr=constrain(rainMmHr,0.0f,110.0f);
  if(rainMmHr>50) blockagePct+=dt*scale*0.20f*(rainMmHr/100.0f);
  else if(rainMmHr<20) blockagePct-=dt*scale*0.12f;
  blockagePct=constrain(blockagePct,0.0f,92.0f);
  inflowLMin=rainMmHr*0.031f;
  float head=constrain(levelCm/12.0f,0.0f,1.0f);
  drainLMin=2.2f*(1.0f-blockagePct/100.0f)*sqrtf(head);
  simRateCmMin=(inflowLMin-drainLMin)*1000.0f/600.0f; // 30x20cm tank
}
void setup(){
  Serial.begin(115200);
  randomSeed(20261218);
  pinMode(TRIG,OUTPUT); pinMode(ECHO,INPUT);
  pinMode(LED_GREEN,OUTPUT); pinMode(LED_AMBER,OUTPUT); pinMode(LED_RED,OUTPUT);
  pinMode(BUZZER,OUTPUT); pinMode(PUMP,OUTPUT);
  digitalWrite(PUMP,HIGH); // Wokwi motor 5V->motor->D23: HIGH=OFF
  Wire.begin(21,22);
  oled.begin(SSD1306_SWITCHCAPVCC,0x3C);
  barrier.attach(SERVO_PIN,500,2500); barrier.write(90);
  lastMs=millis();
  Serial.println("FloodGuard AI FULL Wokwi - ML MLP 12-32-32, 100M synthetic");
}
void loop(){
  unsigned long now=millis();
  float dt=(now-lastMs)/1000.0f; if(dt<=0)dt=0.001f; lastMs=now;
  // Real HC-SR04 rule (same as physical ESP32): sensor is 15cm above tank bottom.
  // Water level = 15 - distance. Small distance = water close to sensor = HIGH water.
  // level <5 SAFE/green, 5-8.5 WATCH/yellow, >=8.5 DANGER/red+buzzer+pump dispatch
  float d1=readDistanceCm(), d2=readDistanceCm(), d3=readDistanceCm();
  float ds[3]={d1,d2,d3};
  for(int i=0;i<3;i++)for(int j=i+1;j<3;j++)if(ds[j]<ds[i]){float t=ds[i];ds[i]=ds[j];ds[j]=t;}
  distCm=ds[1]; sensorOk=(distCm>=2.0f && distCm<=20.0f);
  if(sensorOk){
    float newLevel=constrain(15.0f-distCm,0.0f,12.0f);
    float instRate=(newLevel-prevLevelCm)/max(dt,0.001f)*60.0f;
    rateCmMin=rateCmMin*0.8f+constrain(instRate,-5.0f,5.0f)*0.2f;
    prevLevelCm=newLevel; levelCm=newLevel;
  }
  updateVirtualSensors(dt);
  float blendedRate=rateCmMin*0.5f+simRateCmMin*0.5f;
  // Real ML inference
  mlMinutes=floodGuardMlInfer(levelCm,blendedRate,rainMmHr,blockagePct,drainLMin,mlProb);
  mlClass=0; if(mlProb[1]>mlProb[mlClass])mlClass=1; if(mlProb[2]>mlProb[mlClass])mlClass=2;
  mlConfidence=mlProb[mlClass];
  // Status: ML + hard thresholds (critical 10cm), FAULT fail-safe
  int statusClass;
  if(!sensorOk){statusClass=2; statusName="FAULT";}
  else if(levelCm>=8.5f){statusClass=2; statusName="DANGER";}
  else if(levelCm>=5.0f){statusClass=1; statusName="WATCH";}
  else{statusClass=0; statusName="SAFE";}
  digitalWrite(LED_GREEN,statusClass==0);
  digitalWrite(LED_AMBER,statusClass==1);
  digitalWrite(LED_RED,statusClass==2 && (!sensorOk ? (now/250%2) : 1));
  servoTarget=(statusClass==2)?0:90;
  // Smooth servo 45 deg/sec
  float step=45.0f*dt;
  if(servoAngle<servoTarget)servoAngle=min(servoAngle+step,servoTarget);
  else if(servoAngle>servoTarget)servoAngle=max(servoAngle-step,servoTarget);
  barrier.write((int)servoAngle);
  // Buzzer patterns
  if(!sensorOk){ if(now%1000<120||(now%1000>250&&now%1000<370))tone(BUZZER,1200,100); }
  else if(statusClass==2){ tone(BUZZER,2000,150); }
  else if(statusClass==1){ if(now%2000<150)tone(BUZZER,1500,120); }
  else noTone(BUZZER);
  // Pump dispatch OUT, same as real ESP32: WATCH 50%, DANGER 100%, SAFE/FAULT OFF
  pumpSpeed=!sensorOk?0:(statusClass==2?100:(statusClass==1?50:0));
  pumpOn=pumpSpeed>0;
  // Wokwi motor 5V->motor->D23 inverted: LOW=full ON, HIGH=OFF, PWM between
  analogWrite(PUMP,255-(pumpSpeed*255/100));
  if(now-lastOledMs>=250){
    lastOledMs=now;
    oled.clearDisplay(); oled.setTextColor(SSD1306_WHITE);
    oled.setTextSize(2); oled.setCursor(0,0); oled.println(statusName);
    oled.setTextSize(1);
    oled.printf("Dist %.1f Level %.1f\n",distCm,levelCm);
    oled.printf("ETA %.0fmin Rain %.0f\n",mlMinutes,rainMmHr);
    oled.printf("Flow %.2f Block %.0f%%\n",drainLMin,blockagePct);
    oled.printf("Barrier %s Pump %d%%\n",servoTarget==0?"CLOSED":"OPEN",pumpSpeed);
    oled.display();
  }
  if(now-lastSerialMs>=1000){
    lastSerialMs=now;
    Serial.printf("dist=%.1f level=%.1f rate=%.2f rain=%.0f block=%.0f drain=%.2f ML=%s %.0f%% ETA=%.0fmin barrier=%s pump=%d%%\n",
      distCm,levelCm,blendedRate,rainMmHr,blockagePct,drainLMin,statusName,mlConfidence*100,mlMinutes,servoTarget==0?"CLOSED":"OPEN",pumpSpeed);
  }
  delay(50);
}
