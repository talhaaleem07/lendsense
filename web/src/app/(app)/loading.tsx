import { Card, Skeleton } from "@/components/ui/DataDisplay";

export default function AppSegmentLoading() {
  return (
    <div className="space-y-4" aria-label="Loading workspace">
      <Skeleton className="h-8 w-56" />
      <Card>
        <div className="space-y-3">
          <Skeleton className="h-6 w-full" />
          <Skeleton className="h-10 w-full" />
          <Skeleton className="h-10 w-full" />
        </div>
      </Card>
    </div>
  );
}
