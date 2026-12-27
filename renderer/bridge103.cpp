// Adapter built against the sibling camera-research checkout. No source copied.
#define main camera_research_cli_main
#include "../../camera-research/experiments/pwm_rolling_shutter/pwm.cpp"
#undef main

int main() {
    constexpr int w = 1920, h = 1080;
    std::vector<std::array<double,3>> rgb(w*h);
    double sigma[3];
    for (int c=0;c<3;++c) {
        sigma[c] = diffraction_sigma_um(bayer_lambda_nm(c),16.0)/18.75;
        std::printf("%.0f %.12f\n", bayer_lambda_nm(c),sigma[c]);
    }
    for (const char* tag: {"off","on"}) {
        FILE* f=std::fopen((std::string(tag)+".bin").c_str(),"rb");
        if(!f || std::fread(rgb.data(),sizeof(rgb[0]),rgb.size(),f)!=rgb.size())return 1;
        std::fclose(f);
        blur_rgb_optical(rgb,w,h,sigma);
        f=std::fopen((std::string(tag)+"-analytic.bin").c_str(),"wb");
        if(!f || std::fwrite(rgb.data(),sizeof(rgb[0]),rgb.size(),f)!=rgb.size())return 2;
        std::fclose(f);
    }
}
