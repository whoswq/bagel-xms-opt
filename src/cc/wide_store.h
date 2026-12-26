// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cerrno>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/statvfs.h>
#include <unistd.h>

namespace bagel { namespace cc { namespace wide {

// A flat buffer in RAM or a shared, preallocated scratch mapping. The
// allocation is uninitialized in RAM. Neither mode requires a separate
// staging buffer. The mapping keeps the anonymous inode alive after close.
class Storage {
  struct Release {
    std::size_t bytes;
    void operator()(double* p) const noexcept {
      if (bytes) ::munmap(p,bytes);
      else delete[] p;
    }
  };
  std::unique_ptr<double[],Release> ptr_;

  struct File {
    int fd = -1;
    ~File() { if (fd>=0) ::close(fd); }
  };

 public:
  Storage(std::size_t words,bool disk,const std::string& dir)
      : ptr_(nullptr,Release{0}) {
    using namespace std;
    static_assert(sizeof(off_t)>=8,"Wide CCSD requires large-file support");
    if (!words) return;
    if (words>size_t(numeric_limits<ptrdiff_t>::max())/sizeof(double) ||
        words>numeric_limits<off_t>::max()/sizeof(double))
      throw length_error("CCSD storage size overflow");
    if (!disk) {
      ptr_.reset(new double[words]);
      return;
    }
    if (dir.empty() || dir.find('\0')!=string::npos)
      throw invalid_argument("CCSD disk storage requires a scratch directory");
    File file;
#ifdef O_TMPFILE
    file.fd=::open(dir.c_str(),O_TMPFILE|O_RDWR|O_CLOEXEC,0600);
#endif
    if (file.fd<0) {
      // Filesystems without O_TMPFILE still get an exclusive new file.
      string path=dir+"/bagel-cc-XXXXXX";
      file.fd=::mkstemp(&path[0]);
      if (file.fd<0) throw system_error(errno,generic_category(),"Create CCSD scratch file");
      if (::unlink(path.c_str())!=0)
        throw system_error(errno,generic_category(),"Unlink CCSD scratch file");
    }
    const size_t bytes=words*sizeof(double);
    struct statvfs space;
    if (::fstatvfs(file.fd,&space))
      throw system_error(errno,generic_category(),"Check CCSD scratch space");
    const auto block=space.f_frsize ? space.f_frsize : space.f_bsize;
    if (!block || (bytes-1)/block+1>space.f_bavail)
      throw system_error(ENOSPC,generic_category(),"Insufficient CCSD scratch space");
    // A sparse file could pass the size check but SIGBUS on the first
    // dirty page. Reserve the blocks before publishing any pointer.
    int err;
    do { err=::posix_fallocate(file.fd,0,static_cast<off_t>(bytes)); } while (err==EINTR);
    if (err) throw system_error(err,generic_category(),"Reserve CCSD scratch space");
    void* p=::mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_SHARED,file.fd,0);
    if (p==MAP_FAILED) throw system_error(errno,generic_category(),"Map CCSD scratch file");
    ptr_.get_deleter().bytes=bytes;
    ptr_.reset(static_cast<double*>(p));
  }

  double* data() noexcept { return ptr_.get(); }
  const double* data() const noexcept { return ptr_.get(); }
};

} } }
