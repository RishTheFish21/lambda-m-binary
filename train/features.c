/* Writes the interpreter's own 22 features for each 784-byte image on stdin. */
#define main interpreter_main
#include "../lambda-b.c"
#undef main
int main(void) {
    float x[DIRS];
    imagine();
    while (fread(image, 1, PIXELS, stdin) == PIXELS) { features(image, x); fwrite(x, sizeof *x, DIRS, stdout); }
    return 0;
}
