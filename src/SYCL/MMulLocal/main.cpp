#include <sycl/sycl.hpp>
#include <chrono>

void exceptionHandler(sycl::exception_list exceptions)
{
  for (std::exception_ptr const &e : exceptions)
  {
    try
    {
      std::rethrow_exception(e);
    }
    catch (sycl::exception const &e)
    {
      std::cout << "Caught asynchronous SYCL exception:\n"
                << e.what() << std::endl;
    }
  }
}

int main(int argc, char *argv[])
{
  int size = 1024;
  int wgsize = 16;
  bool detailedOutput = true;
  bool MismatchFound = false;
  if (argc > 1)
  {
    if (strcmp(argv[1], "-h") == 0)
    {
      std::cout << "Usage of Matmul: main.exe [size=" << size << "] [wgsize=" << wgsize << "] [-v]\n";
      std::cout << "Size must be smaller than " << (1024 * 14) << "\n";
      std::cout << "If -v is preset only the time will be in the output" << std::endl;
      return 0;
    }
    size = atoi(argv[1]);
    if (argc > 2)
      wgsize = atoi(argv[2]);
    if (argc > 3 && strcmp(argv[3], "-v") == 0)
      detailedOutput = false;
  }

  if (size <= 0 || size >= 1024 * 14)
    size = 1024;

#ifdef _WIN32
  auto vecAHost = static_cast<float *>(_aligned_malloc(size * size * sizeof(float), 4096));
  auto vecBHost = static_cast<float *>(_aligned_malloc(size * size * sizeof(float), 4096));
  auto vecCHost = static_cast<float *>(_aligned_malloc(size * size * sizeof(float), 4096));
#else
  auto vecAHost = static_cast<float *>(aligned_alloc(4096, size * size * sizeof(float)));
  auto vecBHost = static_cast<float *>(aligned_alloc(4096, size * size * sizeof(float)));
  auto vecCHost = static_cast<float *>(aligned_alloc(4096, size * size * sizeof(float)));
#endif

#pragma omp parallel for collapse(2)
  for (int i = 0; i < size; i++)
  {
    for (int j = 0; j < size; j++)
    {
      vecAHost[i * size + j] = 10000.0f * i + j;
      vecBHost[i * size + j] = (i == j) ? 1.0f : 0.0f;
      vecCHost[i * size + j] = -42.0f;
    }
  }

  try
  {
    auto start = std::chrono::high_resolution_clock::now();

    // Creating buffer of 4 ints to be used inside the kernel code
    sycl::buffer<float, 2> vecA(vecAHost, sycl::range<2>(size, size));
    sycl::buffer<float, 2> vecB(vecBHost, sycl::range<2>(size, size));
    sycl::buffer<float, 2> vecC(vecCHost, sycl::range<2>(size, size));

    // Creating SYCL queue
    sycl::queue queue{sycl::default_selector_v, exceptionHandler, sycl::property::queue::enable_profiling()};

    if (detailedOutput)
      std::cout << "Running Matrix multiplication with " << size << "x" << size << " on workgroups " << wgsize << "x" << wgsize << "\n";

    // Size of index space for kernel
    sycl::nd_range<2> NumOfWorkItems{vecA.get_range(), sycl::range<2>(wgsize, wgsize)};

    // Submitting command group(work) to queue
    auto event = queue.submit([&](sycl::handler &cgh) {
      // Getting write only access to the vecA on a device
      auto AccessorB = vecB.get_access<sycl::access::mode::read>(cgh);
      auto AccessorA = vecA.get_access<sycl::access::mode::read>(cgh);
      auto AccessorC = vecC.get_access<sycl::access::mode::write>(cgh);
      auto AccessorLocalA = sycl::local_accessor<float, 2>(sycl::range<2>(wgsize, wgsize), cgh);
      auto AccessorLocalB = sycl::local_accessor<float, 2>(sycl::range<2>(wgsize, wgsize), cgh);
      // Executing kernel
      cgh.parallel_for<class VecAdd>(
          NumOfWorkItems, [=](sycl::nd_item<2> item) {
            auto group = item.get_group();
            
            float temp = 0;
            uint32_t idy = item.get_global_id()[0];
            uint32_t idx = item.get_global_id()[1];
            uint32_t idly = item.get_local_id()[0];
            uint32_t idlx = item.get_local_id()[1];
            uint32_t idgy = group.get_group_id()[0];
            uint32_t idgx = group.get_group_id()[1];
            uint32_t numgy = group.get_group_range()[0];
            uint32_t sizegy = group.get_local_range()[0];
            uint32_t sizegx = group.get_local_range()[1];
            
            for (uint32_t i = 0; i < numgy; i++) {
              AccessorLocalA[item.get_local_id()] = AccessorA[idgy * sizegy + idly][i * sizegy + idlx];
              AccessorLocalB[item.get_local_id()] = AccessorB[i * sizegy + idly][idgx * sizegx + idlx];
              
              sycl::group_barrier(group);

              for (uint32_t j = 0; j < sizegy; j++)
              {
                temp += AccessorLocalA[idly][j] * AccessorLocalB[j][idlx];
              }
              sycl::group_barrier(group);
            }
            
            AccessorC[item.get_global_id()] = temp;
          });
    });

    auto profilingStart = std::chrono::nanoseconds(event.get_profiling_info<sycl::info::event_profiling::command_start>());
    auto profilingEnd = std::chrono::nanoseconds(event.get_profiling_info<sycl::info::event_profiling::command_end>());

    {
      // Getting read only access to the buffer on the host.
      // Implicit barrier waiting for queue to complete the work.
      auto HostAccessorC = vecC.get_host_access(sycl::read_only);

      auto end = std::chrono::high_resolution_clock::now();
      if (detailedOutput)
      {
        std::cout << "Host Time taken " << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count() << " ms \n";
        std::cout << "Kernel Time " << profilingEnd.count() << " " << profilingStart.count() << " " << std::chrono::duration_cast<std::chrono::milliseconds>(profilingEnd - profilingStart).count() << " ms \n";
      }
      else
      {
        std::cout << size << ";" << wgsize << ";SYCL " << queue.get_context().get_platform().get_info<sycl::info::platform::version>() << " "
                  << queue.get_device().get_info<sycl::info::device::name>() << ";"
                  << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count() << ";"
                  << std::chrono::duration_cast<std::chrono::milliseconds>(profilingEnd - profilingStart).count() << "\n";
      }
      auto HostAccessorA = vecA.get_host_access(sycl::read_only);
      auto HostAccessorB = vecB.get_host_access(sycl::read_only);

      if (detailedOutput)
        std::cout << "0 out of " << vecC.get_range()[0] << "\r";

        // // Check the results
#pragma omp parallel for collapse(2)
      for (unsigned long long i = 0; i < vecC.get_range()[0]; i++)
      {
        for (unsigned long long j = 0; j < vecC.get_range()[1]; j++)
        {
          if (HostAccessorC[i][j] != HostAccessorA[i][j])
          {
#pragma omp critical
            {
              std::cout << "The result is incorrect for element: " << i << ", " << j
                        << " , " << HostAccessorC[i][j] << " expected: " << HostAccessorA[i][j]
                        << std::endl;
              MismatchFound = true;
              // break;
            }
          }
          if (HostAccessorB[i][j] != (i == j) ? 1 : 0)
          {
#pragma omp critical
            {
              std::cout << "The B result is incorrect for element: " << i << ", " << j
                        << " , " << HostAccessorB[i][j] << " expected: " << (i == j)
                        << std::endl;
              MismatchFound = true;
            }
          }
        }
        if (detailedOutput)
          std::cout << (i + 1) << " out of " << vecC.get_range()[0] << "\r";
      }
    }
    if (!MismatchFound && detailedOutput)
    {
      std::cout << "The results are correct!" << std::endl;
    }
  }
  catch (sycl::exception const &e)
  {
    std::cout << "Caught synchronous SYCL exception:\n"
              << e.what() << std::endl;
    return 1;
  }

#if _WIN32
  _aligned_free(vecCHost);
  _aligned_free(vecBHost);
  _aligned_free(vecAHost);
#else
  free(vecCHost);
  free(vecBHost);
  free(vecAHost);
#endif

  return MismatchFound;
}