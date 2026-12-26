#pragma once

#include <cstdlib>
#include <iostream>

#ifndef CHECK
#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::cerr << "FAIL at " << __FILE__ << ":" << __LINE__ << ": " << #cond << "\n"; \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)
#endif
